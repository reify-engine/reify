#pragma once
// Built-in C++23 Zero-Penetration QA Gate (matches char_qa exact math & thresholds + AE-RIG-26+6 helpers + Quadruped poses)

#include "ae/geo/rigging.hpp"
#include <string>
#include <vector>

namespace ae::geo {

enum class SkinMode { LBS, DQS };

struct PoseSpec {
    std::string name;
    std::string description;
    Vec3 rootTranslation{0, 0, 0};
    std::vector<Quat> localRotations;
};

struct EvaluatedPose {
    std::vector<Transform> boneWorld;
    std::vector<Transform> skinDelta;
    std::vector<Mat3x4> skinMatrices;
    std::vector<DualQuat> skinDualQuats;
    std::vector<Transform> socketWorld;
};

struct QaThresholds {
    float maxEdgeStretch = 1.65f;
    float minEdgeCompress = 0.45f;
    float minTriAreaRatio = 0.35f;
    float maxTriAreaRatio = 2.60f;
    int maxAllowedSelfHits = 0;
    int maxAllowedSocketHits = 0;
};

struct StaticAuditReport {
    int unnormalizedWeightVerts = 0;
    int zeroWeightVerts = 0;
    int invalidBoneIndexVerts = 0;
    int nonManifoldEdges = 0;
    int openEdges = 0;
    int degenerateTris = 0;
    int invertedNormalTris = 0;
    int adjacentInconsistentEdges = 0;
    int invertedVolumeComponents = 0;
    double totalSignedVolume = 0.0;
    int selfIntersectingTriPairs = 0;
    bool sdfOutwardChecked = false;
    float sdfOutwardAgreementRatio = 1.0f;
    bool passed() const {
        return unnormalizedWeightVerts == 0 && zeroWeightVerts == 0 &&
               invalidBoneIndexVerts == 0 && nonManifoldEdges == 0 &&
               openEdges == 0 && degenerateTris == 0 && invertedNormalTris == 0 &&
               adjacentInconsistentEdges == 0 && invertedVolumeComponents == 0 &&
               selfIntersectingTriPairs == 0 &&
               (!sdfOutwardChecked || sdfOutwardAgreementRatio >= 0.95f);
    }
};

struct PoseQaReport {
    std::string poseName;
    bool passed = false;
    int selfIntersectionCount = 0;
    int socketPenetrationCount = 0;
    int rawSocketContacts = 0;
    int allowedAnchorGripContacts = 0;   // Dominant hand_R body tri <-> cylindrical grip tri ONLY
    int nonGripSocketPenetrations = 0;   // Non-grip attachment geometry hitting ANY body part
    int gripNonAnchorPenetrations = 0;   // Grip hitting non-hand body part
    float worstEdgeStretch = 1.0f;
    float worstEdgeCompress = 1.0f;
    float minAreaRatio = 1.0f;
    float maxAreaRatio = 1.0f;
    int overStretchedEdges = 0;
    int overCompressedEdges = 0;
    int collapsedAreaTris = 0;
    double cpuMs = 0.0;
};

struct FullQaReport {
    std::string assetName;
    std::string skinMode;
    uint32_t vertCount = 0;
    uint32_t triCount = 0;
    uint32_t boneCount = 0;
    StaticAuditReport staticAudit;
    std::vector<PoseQaReport> poses;
    bool overallPassed = false;
    double totalCpuMs = 0.0;
};

EvaluatedPose evaluatePose(const RiggedCharacter& ch, const PoseSpec& pose);
void skinMesh(const RiggedCharacter& ch, const EvaluatedPose& ep, SkinMode mode,
              std::vector<Vec3>& outPos, std::vector<Vec3>& outNrm);

// 7 canonical humanoid stress poses with automatic helper-bone driving (pauldron, forearm_twist, skirt)
std::vector<PoseSpec> buildHumanoidStressPoses(const RiggedCharacter& ch);

// 8 strictly separated unseen holdout extreme poses (110/120/130/135 deg knees + compound diagonal poses)
// NEVER used during rigging weight calibration!
std::vector<PoseSpec> buildHumanoidUnseenHoldoutPoses(const RiggedCharacter& ch);

// 4 quadruped extreme poses (bind_stand, gallop_stride, leap_pounce, slope_stance)
std::vector<PoseSpec> buildQuadrupedStressPoses(const RiggedCharacter& ch);

StaticAuditReport runStaticAudit(const RiggedCharacter& ch, const std::vector<SdfNode>* sdfNodes = nullptr);

FullQaReport runFullQaGate(
    const RiggedCharacter& ch,
    const std::vector<PoseSpec>& poses,
    SkinMode mode,
    bool excludeGripContractFaces = true,
    const QaThresholds& thresh = {},
    const std::vector<SdfNode>* sdfNodes = nullptr);

} // namespace ae::geo
