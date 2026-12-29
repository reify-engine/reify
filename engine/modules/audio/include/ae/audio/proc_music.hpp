#pragma once

#include "ae/audio/common.hpp"

namespace ae::audio {

enum class MusicState : uint8_t {
    Explore = 0,
    Combat = 1,
    ClimaxPeak = 2,
    VictoryResolve = 3
};

const char* musicStateName(MusicState s);

// Pure C++23 100% deterministic Procedural Adaptive Music Synthesizer (Wave 2 Remaster).
// Zero WAV files, zero soundfonts, zero neural inference, zero heap allocations in renderBlock().
class ProceduralMusicEngine {
public:
    static constexpr int kStringVoices = 6;
    static constexpr int kBrassVoices = 4;
    static constexpr int kPercVoices = 4;

    explicit ProceduralMusicEngine(uint64_t seed = 20261227ULL);

    void reset(uint64_t seed = 20261227ULL);

    // Set target adaptive intensity [0..1]; optionally auto-selects MusicState when overrideState is false.
    void setIntensity(float intensity01, bool autoState = true);
    void setState(MusicState state);

    // Release all active voices & halt new note triggers so shared hall reverb decays naturally (P1-08 13.2s tail)
    void setNoteOff(bool stopped);
    bool isNoteOff() const { return noteOff_; }

    float intensity() const { return targetIntensity_; }
    MusicState state() const { return targetState_; }

    // Renders `frames` stereo samples into outL/outR and reverbSendL/R with ZERO allocations.
    void renderBlock(float* outL, float* outR, float* sendL, float* sendR, int frames);

    uint64_t currentStep() const { return stepIndex_; }
    uint64_t totalRenderedFrames() const { return renderedFrames_; }

private:
    // Physical Karplus-Strong / Bowed String waveguide voice
    struct StringVoice {
        static constexpr int kDelayLen = 2048; // power-of-2, supports down to ~24 Hz
        bool active = false;
        bool bowed = true;
        float delay[kDelayLen]{};
        int writeIdx = 0;
        float delaySamples = 200.0f;
        float lpState = 0.0f;
        float prevNoise = 0.0f;
        float damp = 0.996f;
        float bowForce = 0.0f;
        float bowVel = 0.0f;
        float env = 0.0f;
        float envAttack = 0.001f;
        float envRelease = 0.0005f;
        float gain = 0.25f;
        float panL = 0.707f;
        float panR = 0.707f;
        int gateFrames = 0;
        BiquadF bodyCut;
        BiquadF airPeak;

        void noteOn(float freqHz, float vel, bool isBowed, int durationFrames, float pan, SplitMix64& rng);
        inline float tickSample(SplitMix64& rng);
    };

    // Physical Waveguide Brass voice (French Horn / Trombone) with coupled-phasor harmonic exciter
    struct BrassVoice {
        static constexpr int kDelayLen = 2048;
        bool active = false;
        bool isTrombone = false;
        float delay[kDelayLen]{};
        int writeIdx = 0;
        float delaySamples = 200.0f;
        float phC = 1.0f;
        float phS = 0.0f;
        float phCos = 1.0f;
        float phSin = 0.0f;
        float bellLp = 0.0f;
        float boreDamp = 0.985f;
        float brightness = 0.4f;
        float env = 0.0f;
        float envAttack = 0.0008f;
        float envRelease = 0.0004f;
        float gain = 0.25f;
        float panL = 0.707f;
        float panR = 0.707f;
        int gateFrames = 0;
        BiquadF bellFilter;
        BiquadF presencePeak;

        void noteOn(float freqHz, float vel, bool trombone, int durationFrames, float pan);
        inline float tickSample(SplitMix64& rng);
    };

    // Physical Modal Timpani / Orchestral War-Drum voice with 45-75 Hz sub-punch oscillator
    struct PercVoice {
        static constexpr int kModes = 6;
        bool active = false;
        int remaining = 0;
        int age = 0;
        float c[kModes]{};
        float s[kModes]{};
        float cosStep[kModes]{};
        float sinStep[kModes]{};
        float decay[kModes]{};
        float amp[kModes]{};
        // Dedicated 45-75 Hz sub-membrane punch
        float subPhase = 0.0f;
        float subFreqNow = 60.0f;
        float subFreqEnd = 52.0f;
        float subFreqSweep = 0.999f;
        float subEnv = 0.0f;
        float subDecay = 0.9995f;
        float malletEnv = 0.0f;
        float noiseEnv = 0.0f;
        float snapEnv = 0.0f;
        float gain = 0.35f;
        float panL = 0.707f;
        float panR = 0.707f;
        BiquadF malletLp;
        BiquadF snapBp;

        void triggerTimpani(float freqHz, float vel, float pan, SplitMix64& rng);
        void triggerWarDrum(float freqHz, float vel, bool rimAccent, float pan, SplitMix64& rng);
        inline float tickSample(SplitMix64& rng);
    };

    void advanceSequencerStep();

    SplitMix64 rng_{20261227ULL};
    uint64_t seed_ = 20261227ULL;
    uint64_t renderedFrames_ = 0;
    uint64_t stepIndex_ = 0;
    int samplesUntilNextStep_ = 0;
    int stepSamples_ = 6000; // 120 BPM 16th-note at 48kHz (exact integer!)

    float targetIntensity_ = 0.2f;
    float smoothIntensity_ = 0.2f;
    MusicState targetState_ = MusicState::Explore;
    bool noteOff_ = false;

    // Sample-smoothed crossfade layer gains (guarantee zero click on state switch)
    float gExplore_ = 1.0f;
    float gCombat_ = 0.0f;
    float gClimax_ = 0.0f;
    float gVictory_ = 0.0f;

    StringVoice strings_[kStringVoices]{};
    BrassVoice brass_[kBrassVoices]{};
    PercVoice perc_[kPercVoices]{};

    // P1-08 BGM Mastering Bus EQ: 180-350 Hz mud cut + 3-10 kHz air shelf + 55 Hz sub body (zero-alloc)
    BiquadF mudCutL_, mudCutR_;
    BiquadF airShelfL_, airShelfR_;
    BiquadF subBodyL_, subBodyR_;
};

} // namespace ae::audio
