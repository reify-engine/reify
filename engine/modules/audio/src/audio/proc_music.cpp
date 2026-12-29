#include "ae/audio/proc_music.hpp"

namespace ae::audio {

const char* musicStateName(MusicState s) {
    switch (s) {
        case MusicState::Explore:        return "explore";
        case MusicState::Combat:         return "combat";
        case MusicState::ClimaxPeak:     return "climax_peak";
        case MusicState::VictoryResolve: return "victory_resolve";
    }
    return "unknown";
}

// --- 1. Physical Karplus-Strong / Bowed String Waveguide Voice (P1-08 Remaster) ---

void ProceduralMusicEngine::StringVoice::noteOn(float freqHz, float vel, bool isBowed,
                                                int durationFrames, float pan, SplitMix64& rng) {
    freqHz = clampf(freqHz, 36.0f, 3200.0f);
    delaySamples = clampf(static_cast<float>(kSampleRate) / freqHz - 0.5f, 12.0f, float(kDelayLen - 4));
    bowed = isBowed;
    active = true;
    gateFrames = durationFrames;
    gain = clampf(vel, 0.05f, 1.0f) * (isBowed ? 0.25f : 0.29f);

    float panA = (clampf(pan, -1.0f, 1.0f) * 0.5f + 0.5f) * (kPiF * 0.5f);
    panL = detCosF(panA);
    panR = detSinF(panA);

    if (isBowed) {
        damp = 0.9968f;
        bowForce = 0.19f + 0.16f * vel;
        bowVel = 0.30f + 0.16f * vel;
        envAttack = 1.0f / (0.040f * kSampleRate);
        envRelease = 1.0f / (0.18f * kSampleRate);
    } else {
        damp = 0.9922f;
        bowForce = 0.0f;
        bowVel = 0.0f;
        envAttack = 1.0f / (0.0035f * kSampleRate);
        envRelease = 1.0f / (0.085f * kSampleRate);
    }

    // Seed waveguide with brighter, balanced impulse (keeps 3-10 kHz string bow-attack air)
    int seedLen = std::min(kDelayLen - 1, static_cast<int>(delaySamples) + 2);
    float prev = 0.0f;
    float seedAmp = isBowed ? (0.12f * vel) : (0.62f * vel);
    for (int i = 0; i < seedLen; ++i) {
        float w = rng.nextSigned() * seedAmp;
        prev = 0.32f * prev + 0.68f * w;
        delay[(writeIdx - i) & (kDelayLen - 1)] = prev;
    }

    // P1-08: Cut low-mid mud around 240 Hz instead of boosting +4.5 dB, and restore 3.8-5.5 kHz bow air!
    bodyCut.fromDouble(Biquad::peaking(kSampleRate, 240.0, 1.05, -2.5));
    double airFc = (freqHz < 220.0f) ? 3600.0 : 4800.0;
    airPeak.fromDouble(Biquad::peaking(kSampleRate, airFc, 1.15, 4.8));
}

inline float ProceduralMusicEngine::StringVoice::tickSample(SplitMix64& rng) {
    if (!active) return 0.0f;
    constexpr int kMask = kDelayLen - 1;

    float readPos = static_cast<float>(writeIdx) - delaySamples;
    int i0 = static_cast<int>(detFloorF(readPos));
    float frac = readPos - static_cast<float>(i0);
    float d0 = delay[i0 & kMask];
    float d1 = delay[(i0 + 1) & kMask];
    float sig = d0 + (d1 - d0) * frac;

    // Brighter bridge reflection damping preserves high-order string overtones (3-10 kHz)
    lpState = (bowed ? 0.76f : 0.72f) * sig + (bowed ? 0.24f : 0.28f) * lpState;
    float fb = lpState * damp;

    // Continuous nonlinear Helmholtz bow-friction + high-frequency bow-hair rosin air
    float rosinAir = 0.0f;
    if (bowed && gateFrames > 0) {
        float vRel = bowVel - fb;
        float friction = vRel / (1.0f + 5.0f * vRel * vRel);
        float w = rng.nextSigned();
        float hfNoise = (w - prevNoise) * 0.5f; // 1st-order highpass bow rosin texture
        prevNoise = w;
        rosinAir = hfNoise * 0.032f * env;
        fb = detTanhF(fb + (friction * bowForce + hfNoise * 0.018f) * env);
    }

    delay[writeIdx] = fb;
    writeIdx = (writeIdx + 1) & kMask;

    if (gateFrames > 0) {
        --gateFrames;
        env = std::min(1.0f, env + envAttack);
    } else {
        env = std::max(0.0f, env - envRelease);
        if (env <= 1e-5f) {
            active = false;
            return 0.0f;
        }
    }

    float bodyOut = airPeak.process(bodyCut.process(sig + rosinAir));
    return bodyOut * env * gain;
}

// --- 2. Physical Waveguide Brass Voice (P1-08 Remaster: coupled phasor + bright brass air) ---

void ProceduralMusicEngine::BrassVoice::noteOn(float freqHz, float vel, bool trombone,
                                               int durationFrames, float pan) {
    freqHz = clampf(freqHz, 55.0f, 1100.0f);
    delaySamples = clampf(static_cast<float>(kSampleRate) / freqHz - 0.5f, 20.0f, float(kDelayLen - 4));
    isTrombone = trombone;
    active = true;
    gateFrames = durationFrames;

    float w = kTwoPiF * freqHz / kSampleRate;
    phC = 1.0f;
    phS = 0.0f;
    phCos = detCosF(w);
    phSin = detSinF(w);

    gain = clampf(vel, 0.08f, 1.0f) * (trombone ? 0.27f : 0.24f);
    boreDamp = trombone ? 0.985f : 0.989f;
    brightness = trombone ? (0.62f + 0.42f * vel) : (0.42f + 0.34f * vel);

    envAttack = 1.0f / ((trombone ? 0.028f : 0.048f) * kSampleRate);
    envRelease = 1.0f / (0.16f * kSampleRate);

    float panA = (clampf(pan, -1.0f, 1.0f) * 0.5f + 0.5f) * (kPiF * 0.5f);
    panL = detCosF(panA);
    panR = detSinF(panA);

    // P1-08: Open bell radiation LP (4.5-8.2 kHz) + 3.8 kHz brass shimmer presence!
    double bellFc = trombone ? (5400.0 + 2800.0 * vel) : (3800.0 + 1800.0 * vel);
    bellFilter.fromDouble(Biquad::lowpass(kSampleRate, bellFc, 0.85));
    presencePeak.fromDouble(Biquad::peaking(kSampleRate, trombone ? 3900.0 : 3200.0, 1.25, 4.2));
}

inline float ProceduralMusicEngine::BrassVoice::tickSample(SplitMix64& rng) {
    if (!active) return 0.0f;
    constexpr int kMask = kDelayLen - 1;

    float readPos = static_cast<float>(writeIdx) - delaySamples;
    int i0 = static_cast<int>(detFloorF(readPos));
    float frac = readPos - static_cast<float>(i0);
    float boreOut = delay[i0 & kMask] * (1.0f - frac) + delay[(i0 + 1) & kMask] * frac;

    // Coupled-form phasor rotation + Chebyshev harmonics 1..5 (ZERO libm calls per sample!)
    float nC = phC * phCos - phS * phSin;
    float nS = phS * phCos + phC * phSin;
    // Periodically preserve unit norm cheaply without sqrt: 1.5 - 0.5*(c^2 + s^2)
    float invR = 1.5f - 0.5f * (nC * nC + nS * nS);
    phC = nC * invR;
    phS = nS * invR;

    float s1 = phS;
    float s2 = 2.0f * phS * phC;
    float s3 = phS * (4.0f * phC * phC - 1.0f);
    float s4 = 2.0f * s2 * (2.0f * phC * phC - 1.0f);
    float s5 = s4 * phC + (2.0f * (2.0f * phC * phC - 1.0f) * (2.0f * phC * phC - 1.0f) - 1.0f) * phS;

    float lip = s1 + 0.42f * s2 + 0.28f * s3 + 0.18f * s4 + 0.11f * s5;
    float breathNoise = rng.nextSigned() * 0.022f;

    float pressure = (gateFrames > 0) ? env : (env * 0.25f);
    bellLp = 0.74f * boreOut + 0.26f * bellLp;
    float excited = detTanhF((0.40f * lip * pressure + 0.68f * bellLp * boreDamp + breathNoise) * (1.0f + brightness * pressure));

    delay[writeIdx] = excited;
    writeIdx = (writeIdx + 1) & kMask;

    if (gateFrames > 0) {
        --gateFrames;
        env = std::min(1.0f, env + envAttack);
    } else {
        env = std::max(0.0f, env - envRelease);
        if (env <= 1e-5f) {
            active = false;
            return 0.0f;
        }
    }

    float radiated = presencePeak.process(bellFilter.process(excited - 0.30f * bellLp));
    return radiated * env * gain;
}

// --- 3. Physical Modal Timpani / Orchestral War-Drum Voice (P1-08: 45-75 Hz sub-punch + crisp rim snap) ---

void ProceduralMusicEngine::PercVoice::triggerTimpani(float freqHz, float vel, float pan, SplitMix64& rng) {
    static constexpr float kTimpRatios[kModes] = {1.00f, 1.50f, 1.98f, 2.44f, 2.90f, 3.35f};
    active = true;
    remaining = static_cast<int>(1.15f * kSampleRate);
    age = 0;
    gain = clampf(vel, 0.1f, 1.0f) * 0.44f;
    malletEnv = 0.62f * vel;
    noiseEnv = 0.0f;
    snapEnv = 0.22f * vel;

    // P1-08: 45-75 Hz deep kettle sub-punch
    subPhase = 0.0f;
    subFreqNow = clampf(freqHz * 1.15f, 75.0f, 110.0f);
    subFreqEnd = clampf(freqHz * 0.65f, 48.0f, 68.0f);
    subFreqSweep = detExpF(-1.0f / (0.032f * kSampleRate));
    subEnv = 0.85f * vel;
    subDecay = detExpF(-1.0f / (0.19f * kSampleRate));

    float panA = (clampf(pan, -1.0f, 1.0f) * 0.5f + 0.5f) * (kPiF * 0.5f);
    panL = detCosF(panA);
    panR = detSinF(panA);

    for (int m = 0; m < kModes; ++m) {
        float f = clampf(freqHz * kTimpRatios[m] * rng.range(0.992f, 1.008f), 45.0f, 4800.0f);
        float w = kTwoPiF * f / kSampleRate;
        c[m] = 0.0f;
        s[m] = 1.0f;
        cosStep[m] = detCosF(w);
        sinStep[m] = detSinF(w);
        float tau = 0.48f / (1.0f + 0.65f * m);
        decay[m] = detExpF(-1.0f / (tau * kSampleRate));
        amp[m] = (m == 0 ? 0.50f : (0.26f / (1.0f + 0.45f * m)));
    }
    malletLp.fromDouble(Biquad::lowpass(kSampleRate, 260.0 + 320.0 * vel, 0.9));
    malletLp.reset();
    snapBp.fromDouble(Biquad::bandpass(kSampleRate, 3600.0, 1.8));
    snapBp.reset();
}

void ProceduralMusicEngine::PercVoice::triggerWarDrum(float freqHz, float vel, bool rimAccent,
                                                      float pan, SplitMix64& rng) {
    static constexpr float kDrumRatios[kModes] = {1.00f, 1.59f, 2.14f, 2.65f, 3.16f, 3.80f};
    active = true;
    remaining = static_cast<int>(0.58f * kSampleRate);
    age = 0;
    gain = clampf(vel, 0.1f, 1.0f) * 0.40f;
    malletEnv = 0.78f * vel;
    noiseEnv = rimAccent ? (0.58f * vel) : (0.18f * vel);
    snapEnv = rimAccent ? (0.85f * vel) : (0.28f * vel);

    // P1-08: 45-75 Hz War Drum sub-punch
    subPhase = 0.0f;
    subFreqNow = 104.0f;
    subFreqEnd = rng.range(48.0f, 64.0f);
    subFreqSweep = detExpF(-1.0f / (0.026f * kSampleRate));
    subEnv = 1.05f * vel;
    subDecay = detExpF(-1.0f / (0.145f * kSampleRate));

    float panA = (clampf(pan, -1.0f, 1.0f) * 0.5f + 0.5f) * (kPiF * 0.5f);
    panL = detCosF(panA);
    panR = detSinF(panA);

    for (int m = 0; m < kModes; ++m) {
        float f = clampf(freqHz * kDrumRatios[m] * rng.range(0.985f, 1.015f), 42.0f, 5600.0f);
        float w = kTwoPiF * f / kSampleRate;
        c[m] = 0.0f;
        s[m] = 1.0f;
        cosStep[m] = detCosF(w);
        sinStep[m] = detSinF(w);
        float tau = 0.19f / (1.0f + 0.55f * m);
        decay[m] = detExpF(-1.0f / (tau * kSampleRate));
        amp[m] = (m == 0 ? 0.52f : (0.24f / (1.0f + 0.35f * m)));
    }
    malletLp.fromDouble(Biquad::lowpass(kSampleRate, rimAccent ? 1850.0 : 420.0, 0.9));
    malletLp.reset();
    snapBp.fromDouble(Biquad::bandpass(kSampleRate, rimAccent ? 4600.0 : 3400.0, 1.5));
    snapBp.reset();
}

inline float ProceduralMusicEngine::PercVoice::tickSample(SplitMix64& rng) {
    if (!active) return 0.0f;
    float sum = 0.0f;
    for (int m = 0; m < kModes; ++m) {
        float nc = (c[m] * cosStep[m] - s[m] * sinStep[m]) * decay[m];
        float ns = (s[m] * cosStep[m] + c[m] * sinStep[m]) * decay[m];
        c[m] = nc;
        s[m] = ns;
        sum += nc * amp[m];
    }

    // 45-75 Hz sub-membrane punch (zero libm calls!)
    subFreqNow = subFreqEnd + (subFreqNow - subFreqEnd) * subFreqSweep;
    subPhase += kTwoPiF * subFreqNow / kSampleRate;
    if (subPhase >= kTwoPiF) subPhase -= kTwoPiF;
    float sub = detSinF(subPhase) * subEnv;
    subEnv *= subDecay;

    float w = rng.nextSigned();
    float mallet = malletLp.process(w * (malletEnv + noiseEnv));
    float snap = snapBp.process(w * snapEnv);
    malletEnv *= 0.9925f;
    noiseEnv *= 0.9955f;
    snapEnv *= 0.9860f;

    float fadeOut = (remaining < 256) ? (static_cast<float>(remaining) / 256.0f) : 1.0f;
    ++age;
    --remaining;
    if (remaining <= 0) active = false;
    return detTanhF((sum + sub * 0.62f + mallet * 0.45f + snap * 0.55f) * 1.15f) * gain * fadeOut;
}

// --- Procedural Adaptive Music Engine (Wave 2 P1-08 Remaster) ---

ProceduralMusicEngine::ProceduralMusicEngine(uint64_t seed) {
    reset(seed);
}

void ProceduralMusicEngine::reset(uint64_t seed) {
    seed_ = seed;
    rng_ = SplitMix64(seed ^ 0xA4093822299F31D0ULL);
    renderedFrames_ = 0;
    stepIndex_ = 0;
    samplesUntilNextStep_ = 0;
    stepSamples_ = 6000; // 120 BPM 16th-note at 48 kHz

    targetIntensity_ = 0.2f;
    smoothIntensity_ = 0.2f;
    targetState_ = MusicState::Explore;
    noteOff_ = false;

    gExplore_ = 1.0f;
    gCombat_ = 0.0f;
    gClimax_ = 0.0f;
    gVictory_ = 0.0f;

    for (auto& v : strings_) v = StringVoice{};
    for (auto& v : brass_) v = BrassVoice{};
    for (auto& v : perc_) v = PercVoice{};

    // P1-08 BGM Mastering Bus EQ:
    //  1) 180-350 Hz mud cut (-4.2 dB @ 245 Hz, Q=0.82)
    //  2) 3-10 kHz orchestral air shelf (+3.6 dB @ 3600 Hz)
    //  3) 58 Hz deep sub foundation (+1.5 dB @ 58 Hz)
    mudCutL_.fromDouble(Biquad::peaking(kSampleRate, 245.0, 0.82, -4.2));
    mudCutR_.fromDouble(Biquad::peaking(kSampleRate, 245.0, 0.82, -4.2));
    airShelfL_.fromDouble(Biquad::highShelf(kSampleRate, 3600.0, 0.707, 3.6));
    airShelfR_.fromDouble(Biquad::highShelf(kSampleRate, 3600.0, 0.707, 3.6));
    subBodyL_.fromDouble(Biquad::peaking(kSampleRate, 58.0, 1.10, 1.5));
    subBodyR_.fromDouble(Biquad::peaking(kSampleRate, 58.0, 1.10, 1.5));
    mudCutL_.reset(); mudCutR_.reset();
    airShelfL_.reset(); airShelfR_.reset();
    subBodyL_.reset(); subBodyR_.reset();
}

void ProceduralMusicEngine::setIntensity(float intensity01, bool autoState) {
    targetIntensity_ = clampf(intensity01, 0.0f, 1.0f);
    if (autoState) {
        if (targetIntensity_ < 0.35f)      targetState_ = MusicState::Explore;
        else if (targetIntensity_ < 0.72f) targetState_ = MusicState::Combat;
        else                               targetState_ = MusicState::ClimaxPeak;
    }
}

void ProceduralMusicEngine::setState(MusicState state) {
    targetState_ = state;
}

void ProceduralMusicEngine::setNoteOff(bool stopped) {
    noteOff_ = stopped;
    if (stopped) {
        // Release all sustained string & brass gates gracefully so hall reverb rings out naturally!
        for (auto& v : strings_) {
            if (v.active && v.gateFrames > 0) v.gateFrames = 0;
        }
        for (auto& v : brass_) {
            if (v.active && v.gateFrames > 0) v.gateFrames = 0;
        }
    }
}

void ProceduralMusicEngine::advanceSequencerStep() {
    if (noteOff_) {
        ++stepIndex_;
        return;
    }

    const int step64 = static_cast<int>(stepIndex_ & 63ULL);
    const int bar = step64 >> 4;
    const int beatStep = step64 & 15;

    static constexpr int kRootExplore[4] = {38, 34, 36, 33};
    static constexpr int kRootCombat[4]  = {38, 34, 31, 33};
    static constexpr int kRootClimax[4]    = {45, 46, 39, 45};
    static constexpr int kRootVictory[4] = {34, 36, 38, 38};

    static constexpr int kThirdExplore[4] = {3, 4, 4, 3};
    static constexpr int kThirdCombat[4]  = {3, 4, 3, 4};
    static constexpr int kThirdClimax[4]    = {4, 3, 4, 4};
    static constexpr int kThirdVictory[4] = {4, 4, 4, 4};

    int root = 38;
    int third = 3;
    switch (targetState_) {
        case MusicState::Explore:        root = kRootExplore[bar]; third = kThirdExplore[bar]; break;
        case MusicState::Combat:         root = kRootCombat[bar];  third = kThirdCombat[bar];  break;
        case MusicState::ClimaxPeak:     root = kRootClimax[bar];    third = kThirdClimax[bar];    break;
        case MusicState::VictoryResolve: root = kRootVictory[bar]; third = kThirdVictory[bar]; break;
    }

    const float intens = smoothIntensity_;

    // --- 1. STRINGS (6 voices: wide stereo panning ±55%..±82% + ±5.5 cents ensemble detune!) ---
    if (targetState_ == MusicState::Explore) {
        if (beatStep == 0) {
            strings_[0].noteOn(detuneCents(static_cast<float>(midiToHz(root)), -5.5f), 0.70f, true, stepSamples_ * 15, -0.68f, rng_);
            strings_[1].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), +5.5f), 0.56f, true, stepSamples_ * 14, +0.68f, rng_);
        }
        if (beatStep == 0 || beatStep == 6 || beatStep == 12) {
            static constexpr int kArp[3] = {12 + 7, 24, 24 + 3};
            int iv = kArp[(beatStep / 6) % 3];
            if (iv == 27) iv = 24 + third;
            float pan = (beatStep == 6) ? +0.72f : -0.72f;
            float cents = (pan < 0.0f) ? -5.0f : +5.0f;
            strings_[2 + ((beatStep / 6) & 1)].noteOn(detuneCents(static_cast<float>(midiToHz(root + iv)), cents),
                                                      0.54f, true, stepSamples_ * 5, pan, rng_);
        }
        if (beatStep == 4 || beatStep == 10) {
            int highIv = (beatStep == 4) ? (24 + third) : (24 + 7);
            strings_[4 + (beatStep == 10 ? 1 : 0)].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + highIv)), (beatStep == 4 ? -6.0f : +6.0f)),
                0.50f, true, stepSamples_ * 7, (beatStep == 4 ? -0.76f : +0.76f), rng_);
        }
    } else if (targetState_ == MusicState::Combat) {
        // Wide alternating L/R spiccato ostinato (±0.72 pan, ±5.5 cents detune)
        static constexpr int kOstPattern[16] = {0, 0, 7, 0,  0, 12, 7, 0,  0, 0, 7, 10,  12, 7, 3, 0};
        int semi = kOstPattern[beatStep];
        if (semi == 3) semi = third;
        float accent = ((beatStep & 3) == 0) ? 0.92f : ((beatStep & 1) == 0 ? 0.72f : 0.58f);
        int slot = (beatStep & 1);
        float pan = (slot == 0) ? -0.74f : +0.74f;
        float cents = (slot == 0) ? -5.5f : +5.5f;
        strings_[slot].noteOn(detuneCents(static_cast<float>(midiToHz(root + semi)), cents),
                              accent, false, stepSamples_ * 2, pan, rng_);

        // Bowed viola counterpoint alternating wide L/R
        if ((beatStep & 3) == 0) {
            static constexpr int kViolaCounter[4] = {12 + 7, 12 + 10, 24, 24 + 7};
            int vs = kViolaCounter[(beatStep >> 2) ^ (bar & 1)];
            int vSlot = (beatStep >> 2) & 1;
            strings_[2 + vSlot].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + vs)), vSlot ? +5.0f : -5.0f),
                0.66f + 0.18f * intens, true, stepSamples_ * 4, vSlot ? +0.62f : -0.62f, rng_);
        }
        // High violin action motif split wide L/R (elevated register adds clean >3 kHz harmonics!)
        if (beatStep == 0 || beatStep == 6 || beatStep == 10 || beatStep == 14) {
            static constexpr int kLeadLine[4][4] = {
                {24, 24 + 3, 24 + 7, 36},
                {24 + 7, 24 + 5, 24 + 3, 24 + 10},
                {24 + 2, 24 + 3, 24 + 7, 36 + 2},
                {24 + 9, 24 + 7, 24 + 4, 36 + 4}
            };
            int idx = (beatStep == 0) ? 0 : (beatStep == 6 ? 1 : (beatStep == 10 ? 2 : 3));
            float vPan = (idx & 1) ? +0.80f : -0.80f;
            strings_[4 + (idx & 1)].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + kLeadLine[bar][idx])), (idx & 1) ? +5.5f : -5.5f),
                0.70f, true, stepSamples_ * 4, vPan, rng_);
        }
    } else if (targetState_ == MusicState::ClimaxPeak) {
        // Dramatic Climax Peak: wide antiphonal L/R bass-cello & high violin tremolo (±65-82% spread, ±5.5 cents!)
        if ((beatStep & 1) == 0) {
            int slot = (beatStep >> 1) & 1;
            int iv = (slot == 0) ? 0 : 7; // distinct L/R intervals -> rich stereo decorrelation!
            strings_[slot].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + iv)), slot ? +5.5f : -5.5f),
                0.82f, false, stepSamples_ * 2, slot ? +0.72f : -0.72f, rng_);
        }
        // High octave violin tremolo bouncing wide Left/Right
        int tremSlot = 4 + (beatStep & 1);
        int tremNote = root + ((beatStep & 1) ? 36 : 24) + ((beatStep & 2) ? 7 : third);
        strings_[tremSlot].noteOn(
            detuneCents(static_cast<float>(midiToHz(tremNote)), (beatStep & 1) ? +6.0f : -6.0f),
            0.76f, false, stepSamples_ * 2, (beatStep & 1) ? +0.82f : -0.82f, rng_);

        // Alternating viola counter-accent Left (beat 0) vs Right (beat 8)
        if (beatStep == 0) {
            strings_[2].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + third)), -5.0f),
                               0.74f, true, stepSamples_ * 7, -0.64f, rng_);
        } else if (beatStep == 8) {
            strings_[3].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), +5.0f),
                               0.74f, true, stepSamples_ * 7, +0.64f, rng_);
        }
    } else {
        // VictoryResolve: wide hall orchestral string chorale (±58-82% spread, distinct L/R voicings, ±5.5 cents!)
        if (beatStep == 0) {
            strings_[0].noteOn(detuneCents(static_cast<float>(midiToHz(root)), -5.5f), 0.72f, true, stepSamples_ * 14, -0.76f, rng_);
            strings_[1].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), +5.5f), 0.74f, true, stepSamples_ * 14, +0.76f, rng_);
            strings_[2].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + third)), -5.0f), 0.72f, true, stepSamples_ * 14, -0.58f, rng_);
            strings_[4].noteOn(detuneCents(static_cast<float>(midiToHz(root + 24 + 7)), +5.5f), 0.76f, true, stepSamples_ * 14, +0.82f, rng_);
        }
        if (beatStep == 4) {
            // Delayed antiphonal soaring violin entry on Left
            strings_[5].noteOn(detuneCents(static_cast<float>(midiToHz(root + 36)), -6.0f), 0.74f, true, stepSamples_ * 12, -0.80f, rng_);
        }
        if (beatStep == 8) {
            // Shimmering high upper-third response on Right
            strings_[3].noteOn(detuneCents(static_cast<float>(midiToHz(root + 36 + third)), +6.0f), 0.72f, true, stepSamples_ * 10, +0.78f, rng_);
        }
    }

    // --- 2. WAVEGUIDE BRASS (4 voices: wide ±50%..±68% spread + ±5 cents detune + antiphonal calls) ---
    if (targetState_ == MusicState::Explore) {
        if ((bar == 0 || bar == 2) && beatStep == 4) {
            brass_[0].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), -4.5f), 0.54f, false, stepSamples_ * 10, -0.56f);
        }
        if (bar == 2 && beatStep == 12) {
            brass_[1].noteOn(detuneCents(static_cast<float>(midiToHz(root + 24 + third)), +4.5f), 0.50f, false, stepSamples_ * 8, +0.58f);
        }
    } else if (targetState_ == MusicState::Combat) {
        if (beatStep == 0) {
            brass_[2].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12)), -5.5f), 0.80f, true,
                             stepSamples_ * 5, -0.72f);
            brass_[3].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), +5.5f), 0.78f, true,
                             stepSamples_ * 6, +0.72f);
        } else if (beatStep == 10) {
            brass_[3].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + third)), +5.5f), 0.78f, true,
                             stepSamples_ * 5, +0.74f);
        }
        if (beatStep == 4 || beatStep == 12) {
            int hornSemi = (beatStep == 4) ? (24 + third) : (24 + 7);
            bool isFirst = (beatStep == 4);
            brass_[isFirst ? 0 : 1].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + hornSemi)), isFirst ? +5.5f : -5.5f),
                0.82f, false, stepSamples_ * 5, isFirst ? +0.76f : -0.76f);
        }
    } else if (targetState_ == MusicState::ClimaxPeak) {
        // Wide antiphonal Climax Peak fanfare: Left horn answers Right trombone (breaks mono collapse!)
        if (beatStep == 0 || beatStep == 6 || beatStep == 12) {
            const int kFanfareL[3] = {12 + 7, 24 + third, 24 + 7};
            static constexpr int kFanfareR[3] = {12, 12 + 7, 24};
            int idx = (beatStep == 0) ? 0 : (beatStep == 6 ? 1 : 2);
            brass_[0].noteOn(detuneCents(static_cast<float>(midiToHz(root + kFanfareL[idx])), -5.5f),
                             0.90f, false, stepSamples_ * 5, -0.68f);
            brass_[2].noteOn(detuneCents(static_cast<float>(midiToHz(root + kFanfareR[idx])), +5.5f),
                             0.88f, true, stepSamples_ * 6, +0.68f);
        }
        if (beatStep == 3 || beatStep == 9) {
            // Syncopated bright trombone stab on opposite side
            bool leftSide = (beatStep == 3);
            brass_[leftSide ? 3 : 1].noteOn(
                detuneCents(static_cast<float>(midiToHz(root + 24 + 4)), leftSide ? -5.0f : +5.0f),
                0.80f, true, stepSamples_ * 3, leftSide ? -0.60f : +0.60f);
        }
    } else {
        // VictoryResolve: wide antiphonal majestic brass fanfare (±55%..±72% spread, staggered entrances!)
        if (beatStep == 0) {
            brass_[0].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12 + 7)), -5.5f), 0.84f, false, stepSamples_ * 12, -0.68f);
            brass_[2].noteOn(detuneCents(static_cast<float>(midiToHz(root + 12)), +5.5f), 0.78f, true, stepSamples_ * 12, +0.58f);
        }
        if (beatStep == 2) {
            brass_[1].noteOn(detuneCents(static_cast<float>(midiToHz(root + 24 + third)), +5.5f), 0.86f, false, stepSamples_ * 12, +0.72f);
        }
        if (beatStep == 6) {
            brass_[3].noteOn(detuneCents(static_cast<float>(midiToHz(root + 24 + 7)), -5.0f), 0.82f, true, stepSamples_ * 10, -0.62f);
        }
    }

    // --- 3. MODAL TIMPANI & WAR DRUMS (P1-08: 45-75 Hz sub-punch + stereo L/R placement) ---
    const float timpHz = static_cast<float>(midiToHz(root));
    const float fifthHz = static_cast<float>(midiToHz(root + 7));

    if (targetState_ == MusicState::Explore) {
        if (beatStep == 0 && (bar == 0 || bar == 2)) {
            perc_[0].triggerTimpani(timpHz, 0.46f, -0.45f, rng_);
        }
    } else if (targetState_ == MusicState::Combat) {
        if (beatStep == 0 || beatStep == 6 || beatStep == 12) {
            perc_[0].triggerTimpani((beatStep == 6 ? fifthHz : timpHz), (beatStep == 0 ? 0.96f : 0.80f), -0.52f, rng_);
        }
        if (beatStep == 4 || beatStep == 10 || beatStep == 14) {
            perc_[2].triggerWarDrum(timpHz * 1.10f, (beatStep == 4 ? 0.92f : 0.76f), (beatStep == 4 || beatStep == 14), +0.56f, rng_);
        }
        if ((beatStep & 1) == 1 && intens > 0.50f) {
            perc_[3].triggerWarDrum(fifthHz * 1.25f, 0.46f * intens, true, (beatStep & 2) ? -0.64f : +0.64f, rng_);
        }
    } else if (targetState_ == MusicState::ClimaxPeak) {
        if (beatStep == 0 || beatStep == 2 || beatStep == 8 || beatStep == 10) {
            perc_[0].triggerTimpani(timpHz, (beatStep == 0 || beatStep == 8) ? 0.98f : 0.84f, -0.56f, rng_);
            perc_[1].triggerTimpani(fifthHz, 0.78f, +0.56f, rng_);
        }
        if ((beatStep & 3) == 2) {
            perc_[2].triggerWarDrum(timpHz * 1.15f, 0.90f, true, (beatStep & 4) ? -0.48f : +0.48f, rng_);
        }
    } else {
        if (beatStep == 0 || (bar == 1 && (beatStep == 12 || beatStep == 14))) {
            perc_[0].triggerTimpani(timpHz, 0.92f, -0.50f, rng_);
        }
        if (beatStep == 4 || (bar == 2 && beatStep == 0)) {
            perc_[1].triggerTimpani(fifthHz, 0.86f, +0.50f, rng_);
        }
    }

    ++stepIndex_;
}

void ProceduralMusicEngine::renderBlock(float* outL, float* outR, float* sendL, float* sendR, int frames) {
    constexpr float kSmoothAlpha = 1.0f / (0.28f * kSampleRate);

    const float tgtExp = (targetState_ == MusicState::Explore) ? 1.0f : 0.0f;
    const float tgtCom = (targetState_ == MusicState::Combat) ? 1.0f : 0.0f;
    const float tgtBos = (targetState_ == MusicState::ClimaxPeak) ? 1.0f : 0.0f;
    const float tgtVic = (targetState_ == MusicState::VictoryResolve) ? 1.0f : 0.0f;

    for (int i = 0; i < frames; ++i) {
        if (samplesUntilNextStep_ <= 0) {
            advanceSequencerStep();
            samplesUntilNextStep_ = stepSamples_;
        }
        --samplesUntilNextStep_;

        smoothIntensity_ += (targetIntensity_ - smoothIntensity_) * kSmoothAlpha;
        gExplore_ += (tgtExp - gExplore_) * kSmoothAlpha;
        gCombat_  += (tgtCom - gCombat_)  * kSmoothAlpha;
        gClimax_    += (tgtBos - gClimax_)    * kSmoothAlpha;
        gVictory_ += (tgtVic - gVictory_) * kSmoothAlpha;

        float sumL = 0.0f, sumR = 0.0f;

        for (int v = 0; v < kStringVoices; ++v) {
            if (strings_[v].active) {
                float y = strings_[v].tickSample(rng_);
                sumL += y * strings_[v].panL;
                sumR += y * strings_[v].panR;
            }
        }
        for (int v = 0; v < kBrassVoices; ++v) {
            if (brass_[v].active) {
                float y = brass_[v].tickSample(rng_);
                sumL += y * brass_[v].panL;
                sumR += y * brass_[v].panR;
            }
        }
        for (int v = 0; v < kPercVoices; ++v) {
            if (perc_[v].active) {
                float y = perc_[v].tickSample(rng_);
                sumL += y * perc_[v].panL;
                sumR += y * perc_[v].panR;
            }
        }

        float presence = 0.88f + 0.28f * smoothIntensity_ + 0.14f * gVictory_ + 0.12f * gClimax_;

        // P1-08 BGM Mastering Bus EQ: 180-350 Hz mud cut + 3-10 kHz air shelf + 58 Hz sub foundation
        float wL = subBodyL_.process(airShelfL_.process(mudCutL_.process(sumL * presence)));
        float wR = subBodyR_.process(airShelfR_.process(mudCutR_.process(sumR * presence)));

        // Deterministic soft console glue (zero libm calls!)
        wL = detTanhF(wL * 0.90f);
        wR = detTanhF(wR * 0.90f);

        outL[i] = wL;
        outR[i] = wR;
        sendL[i] = wL * 0.38f;
        sendR[i] = wR * 0.38f;
    }

    renderedFrames_ += static_cast<uint64_t>(frames);
}

} // namespace ae::audio
