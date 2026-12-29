#pragma once
// Unified ae::anim Runtime, Procedural Motion Synthesizer (Biped + Quadruped), & 10,000-Char 1T==8T Benchmark

#include "ae/anim/combat_feel.hpp"
#include "ae/anim/ik_ground.hpp"
#include "ae/anim/inertialize.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ae::anim {

struct AnimSuiteReport {
    // 1. TRS/DQS 180-deg integrity
    float dqs180BasisLen = 0.0f;
    float lbs180BasisLen = 0.0f;
    int dqsBytesPerBone = sizeof(DualQuat);
    // 2. C2 Quintic Inertializer cancel continuity
    float hardCutPopMm = 0.0f;
    float inertialPopMm = 0.0f;
    float jerkReductionRatio = 0.0f;
    // 3. Biped 2-Bone Foot-Lock & Slope IK
    float bipedFlatSlipMm = 0.0f;
    float bipedSlopeSlipMm = 0.0f;
    float bipedGroundErrMm = 0.0f;
    // 4. Quadruped 4-Paw Slope IK (non-humanoid proof!)
    float quadFlatSlipMm = 0.0f;
    float quadSlopeSlipMm = 0.0f;
    float quadMaxPawErrMm = 0.0f;
    // 5. Motion Matching & XPBD Cloth
    int motionMatchDbEntries = 0;
    float motionMatchQueryUs = 0.0f;
    int xpbdClothPenetrations = 0;
    float xpbdClothMaxStretchMm = 0.0f;
    float bladeHitboxSyncMs = 0.0f;
    bool  bladeHitboxSyncMeasured = false;
    // 6. 10,000-Character Benchmark (1T vs T-thread exact bit-determinism!)
    int benchCharCount = 10000;
    int benchIterations = 10;
    int benchRequestedThreads = 8;
    int benchThreads = 8;
    std::string benchMTLabel = "8T";
    double bench1TMedianMs = 0.0;
    double benchMTMedianMs = 0.0;
    double bench8TMedianMs = 0.0; // Populated only when benchThreads == 8 (A034)
    double benchSpeedup = 0.0;
    uint64_t hash1T = 0;
    uint64_t hashMT = 0;
    uint64_t hash8T = 0;          // Populated only when benchThreads == 8 (A034)
    bool crossThreadDeterministic = false;
    bool allPassed = false;
};

// Synthesize the 6 canonical combat clips for AE-RIG-26
std::vector<CombatClip> synthesizeBipedCombatClips(const Skeleton26& skel);

// Run full ae::anim verification suite (biped + quadruped 4-paw IK + XPBD cloth + 10k 1T==8T bench)
AnimSuiteReport runUnifiedAnimBenchmark(int numThreads = 8);

} // namespace ae::anim
