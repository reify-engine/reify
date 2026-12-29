#pragma once
// Unified Skeleton API (P0-07 integrated):
// - Legacy Skeleton26 & QuadrupedSkeleton (26-bone fixed arrays preserved for 10k bench compatibility)
// - First-class dynamic SkeletonRig supporting 26-bone, 32-bone AE-RIG-26+6, and up to 64-bone palettes
//   with exact parent hierarchy, inverse-bind transforms, concentric helper-bone procedural drivers
//   (pauldron_L/R, forearm_twist_L/R, skirt_F/B), and CPU DQS skinning matching GPU skin_dqs.comp!

#include "ae/anim/anim_math.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::anim {

constexpr int kBoneCount = 26;
constexpr int kHumanoid32BoneCount = 32;
constexpr int kMaxRigBones = 64;

enum BoneId : int {
    B_ROOT = 0, B_HIPS = 1, B_SPINE = 2, B_SPINE1 = 3, B_CHEST = 4, B_NECK = 5, B_HEAD = 6,
    B_CLAVICLE_L = 7, B_UPPER_ARM_L = 8, B_FOREARM_L = 9, B_HAND_L = 10,
    B_CLAVICLE_R = 11, B_UPPER_ARM_R = 12, B_FOREARM_R = 13, B_HAND_R = 14, B_WEAPON_R = 15,
    B_THIGH_L = 16, B_SHIN_L = 17, B_FOOT_L = 18, B_TOE_L = 19,
    B_THIGH_R = 20, B_SHIN_R = 21, B_FOOT_R = 22, B_TOE_R = 23,
    B_CAPE_ROOT = 24, B_SHIELD_L = 25,
    // 6 Concentric Helper Bones (AE-RIG-26+6 = 32-bone palette, exact 1:1 with ae::geo::HumanoidBoneId!)
    B_PAULDRON_L = 26, B_PAULDRON_R = 27,
    B_FOREARM_TWIST_L = 28, B_FOREARM_TWIST_R = 29,
    B_SKIRT_F = 30, B_SKIRT_B = 31
};

enum QuadBoneId : int {
    Q_ROOT = 0, Q_PELVIS = 1, Q_SPINE = 2, Q_CHEST = 3, Q_NECK = 4, Q_HEAD = 5, Q_JAW = 6,
    Q_TAIL0 = 7, Q_TAIL1 = 8, Q_TAIL2 = 9,
    Q_FL_UPPER = 10, Q_FL_LOWER = 11, Q_FL_PAW = 12, Q_FL_TOE = 13,
    Q_FR_UPPER = 14, Q_FR_LOWER = 15, Q_FR_PAW = 16, Q_FR_TOE = 17,
    Q_BL_UPPER = 18, Q_BL_LOWER = 19, Q_BL_PAW = 20, Q_BL_TOE = 21,
    Q_BR_UPPER = 22, Q_BR_LOWER = 23, Q_BR_PAW = 24, Q_BR_TOE = 25
};

struct BoneDef {
    const char* name;
    int parent;
    Vec3 bindLocalPos;
    float minBendDeg;
    float maxBendDeg;
};

struct Pose {
    std::array<BoneTRS, kBoneCount> local{};
};

struct WorldPose {
    std::array<Vec3, kBoneCount> pos{};
    std::array<Quat, kBoneCount> rot{};
    std::array<float, kBoneCount> scale{};
    std::array<DualQuat, kBoneCount> skinDQ{};
    std::array<Mat34, kBoneCount> modelMat{};
};

struct WeaponBladeSegment {
    Vec3 grip;
    Vec3 bladeBase;
    Vec3 bladeTip;
    float radius = 0.09f;
};

// =============================================================================
// First-Class 26 / 32 / 64-Bone Runtime Rig (P0-07 Root-Cause Integration)
// =============================================================================
enum class HelperDriverKind : uint8_t {
    None = 0,
    PauldronFollow,     // Concentric shoulder armor follows fraction of upper_arm rotation
    ForearmTwistShare,  // Distal forearm absorbs fraction of hand axial twist around forearm axis
    SkirtFlareFront,    // Front skirt flares forward (-X) to clear raised thighs
    SkirtFlareBack,     // Back skirt flares backward (+X) to clear trailing stride / crouch
};

struct HelperDriverRule {
    int targetBone = -1;
    int srcBoneA   = -1;
    int srcBoneB   = -1;
    HelperDriverKind kind = HelperDriverKind::None;
    float ratio = 0.5f;
    Vec3  axis{0, 1, 0};
};

struct RigBoneDef {
    std::string name;
    int   parent = -1;
    Vec3  bindLocalPos{};
    Vec3  bindWorldPos{};
    bool  isHelper = false;
    float minBendDeg = 0.0f;
    float maxBendDeg = 180.0f;
};

struct RigPose {
    std::vector<BoneTRS> local;
};

struct RigWorldPose {
    std::vector<Vec3>     pos;
    std::vector<Quat>     rot;
    std::vector<float>    scale;
    std::vector<DualQuat> skinDQ;   // 32-byte DualQuat palette uploaded directly to Vulkan skin_dqs.comp!
    std::vector<Mat34>    modelMat; // World bone transform
    std::vector<Mat34>    skinMat;  // World * InvBind (scale-capable LBS / reference)
};

// Extract twist quaternion of q around unit axis (swing-twist decomposition)
inline Quat extractTwistAroundAxis(const Quat& q, const Vec3& unitAxis) {
    Vec3 p = unitAxis * dot(Vec3{q.x, q.y, q.z}, unitAxis);
    Quat twist{p.x, p.y, p.z, q.w};
    float l = detSqrt(dot(twist, twist));
    if (l < 1e-8f) return Quat::identity();
    twist = twist * (1.0f / l);
    if (twist.w < 0.0f) twist = -twist;
    return twist;
}

class SkeletonRig {
public:
    std::vector<RigBoneDef>       bones;
    std::vector<Vec3>             invBindPos;
    std::vector<HelperDriverRule> helperDrivers;
    std::vector<int>              evalOrder; // Topological evaluation order supporting valid non-topological parents

    int boneCount() const noexcept { return static_cast<int>(bones.size()); }
    bool valid() const noexcept {
        if (bones.empty() || boneCount() > kMaxRigBones) return false;
        if (invBindPos.size() != bones.size()) return false;
        if (!evalOrder.empty() && evalOrder.size() != bones.size()) return false;
        return true;
    }

    int findBone(const std::string& name) const {
        for (size_t i = 0; i < bones.size(); ++i) {
            if (bones[i].name == name) return static_cast<int>(i);
        }
        return -1;
    }

    // Checked rig hierarchy builder validating lengths, finite bind positions, parent indices, and acyclicity (A018).
    // Supports valid non-topological parent indices via topological evaluation order without turning them into roots.
    static bool tryFromBindHierarchy(
        const std::vector<std::string>& names,
        const std::vector<int>& parents,
        const std::vector<Vec3>& bindLocalPos,
        const std::vector<Vec3>& invBindTranslation,
        SkeletonRig& outRig,
        int* outFirstErrorBone = nullptr,
        bool autoAttachHumanoidHelpers = true) {

        outRig = SkeletonRig{};
        if (outFirstErrorBone) *outFirstErrorBone = -1;
        if (names.empty() || names.size() > static_cast<size_t>(kMaxRigBones)) {
            if (outFirstErrorBone) *outFirstErrorBone = 0;
            return false;
        }
        const size_t n = names.size();
        if (parents.size() != n || bindLocalPos.size() != n) {
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(std::min(parents.size(), bindLocalPos.size()));
            return false;
        }
        if (!invBindTranslation.empty() && invBindTranslation.size() != n) {
            if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(invBindTranslation.size());
            return false;
        }

        // Validate parent indices and finite coordinates
        for (size_t i = 0; i < n; ++i) {
            if (!isFiniteVec3(bindLocalPos[i])) {
                if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
                return false;
            }
            if (!invBindTranslation.empty() && !isFiniteVec3(invBindTranslation[i])) {
                if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
                return false;
            }
            const int p = parents[i];
            if (p < -1 || p >= static_cast<int>(n) || p == static_cast<int>(i)) {
                if (outFirstErrorBone) *outFirstErrorBone = static_cast<int>(i);
                return false;
            }
        }

        // Compute deterministic topological order (Kahn-style depth/index order) and reject cycles
        std::vector<uint8_t> state(n, 0u); // 0=unvisited, 1=visiting, 2=done
        std::vector<int> order;
        order.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (state[i] == 2u) continue;
            std::vector<int> chain;
            int cur = static_cast<int>(i);
            while (cur >= 0 && state[static_cast<size_t>(cur)] != 2u) {
                if (state[static_cast<size_t>(cur)] == 1u) {
                    if (outFirstErrorBone) *outFirstErrorBone = cur;
                    return false; // Cycle detected
                }
                state[static_cast<size_t>(cur)] = 1u;
                chain.push_back(cur);
                cur = parents[static_cast<size_t>(cur)];
            }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                state[static_cast<size_t>(*it)] = 2u;
                order.push_back(*it);
            }
        }

        outRig.bones.resize(n);
        outRig.invBindPos.resize(n);
        outRig.evalOrder = std::move(order);

        for (size_t i = 0; i < n; ++i) {
            outRig.bones[i].name = names[i];
            outRig.bones[i].parent = parents[i];
            outRig.bones[i].bindLocalPos = bindLocalPos[i];
            outRig.bones[i].isHelper =
                (names[i] == "pauldron_L" || names[i] == "pauldron_R" ||
                 names[i] == "forearm_twist_L" || names[i] == "forearm_twist_R" ||
                 names[i] == "skirt_F" || names[i] == "skirt_B");
        }

        // Compute bindWorldPos in strict parent-before-child topological order
        for (int bi : outRig.evalOrder) {
            const size_t i = static_cast<size_t>(bi);
            const int p = outRig.bones[i].parent;
            outRig.bones[i].bindWorldPos = (p < 0) ? outRig.bones[i].bindLocalPos
                                                   : (outRig.bones[static_cast<size_t>(p)].bindWorldPos + outRig.bones[i].bindLocalPos);
            outRig.invBindPos[i] = (!invBindTranslation.empty())
                                       ? invBindTranslation[i]
                                       : (-outRig.bones[i].bindWorldPos);
        }

        if (autoAttachHumanoidHelpers) {
            outRig.attachStandardHumanoidHelpers();
        }
        return true;
    }

    // Construct directly from loaded GLB skin (node hierarchy + inverseBindMatrices translation)
    // or from ae::geo::RiggedCharacter. Supports 1..64 bones; returns empty invalid rig on malformed input.
    static SkeletonRig fromBindHierarchy(
        const std::vector<std::string>& names,
        const std::vector<int>& parents,
        const std::vector<Vec3>& bindLocalPos,
        const std::vector<Vec3>& invBindTranslation,
        bool autoAttachHumanoidHelpers = true) {

        SkeletonRig rig;
        (void)tryFromBindHierarchy(names, parents, bindLocalPos, invBindTranslation, rig, nullptr, autoAttachHumanoidHelpers);
        return rig;
    }

    void attachStandardHumanoidHelpers() {
        helperDrivers.clear();
        int iPL = findBone("pauldron_L"), iPR = findBone("pauldron_R");
        int iUL = findBone("upper_arm_L"), iUR = findBone("upper_arm_R");
        int iFTL = findBone("forearm_twist_L"), iFTR = findBone("forearm_twist_R");
        int iFL = findBone("forearm_L"), iFR = findBone("forearm_R");
        int iHL = findBone("hand_L"), iHR = findBone("hand_R");
        int iSF = findBone("skirt_F"), iSB = findBone("skirt_B");
        int iTL = findBone("thigh_L"), iTR = findBone("thigh_R");

        if (iPL >= 0 && iUL >= 0) {
            helperDrivers.push_back({iPL, iUL, -1, HelperDriverKind::PauldronFollow, 0.52f, {0, 0, 1}});
        }
        if (iPR >= 0 && iUR >= 0) {
            helperDrivers.push_back({iPR, iUR, -1, HelperDriverKind::PauldronFollow, 0.52f, {0, 0, 1}});
        }
        if (iFTL >= 0 && iFL >= 0 && iHL >= 0) {
            Vec3 axL = normalize(bones[iHL].bindWorldPos - bones[iFL].bindWorldPos);
            helperDrivers.push_back({iFTL, iHL, iFL, HelperDriverKind::ForearmTwistShare, 0.50f, axL});
        }
        if (iFTR >= 0 && iFR >= 0 && iHR >= 0) {
            Vec3 axR = normalize(bones[iHR].bindWorldPos - bones[iFR].bindWorldPos);
            helperDrivers.push_back({iFTR, iHR, iFR, HelperDriverKind::ForearmTwistShare, 0.50f, axR});
        }
        if (iSF >= 0 && iTL >= 0 && iTR >= 0) {
            helperDrivers.push_back({iSF, iTL, iTR, HelperDriverKind::SkirtFlareFront, 0.65f, {1, 0, 0}});
        }
        if (iSB >= 0 && iTL >= 0 && iTR >= 0) {
            helperDrivers.push_back({iSB, iTL, iTR, HelperDriverKind::SkirtFlareBack, 0.45f, {1, 0, 0}});
        }
    }

    RigPose bindPose() const {
        RigPose p;
        p.local.resize(bones.size());
        for (size_t i = 0; i < bones.size(); ++i) {
            p.local[i] = {bones[i].bindLocalPos, Quat::identity(), 1.0f};
        }
        return p;
    }

    // Procedurally drive the 6 concentric helper bones from core 26-bone rotations!
    // If a pose left helper bone rotation at identity, compute it deterministically from its driver rule.
    void driveHelperBones(RigPose& localPose) const {
        const int n = boneCount();
        if (static_cast<int>(localPose.local.size()) < n) return;
        for (const auto& rule : helperDrivers) {
            if (rule.targetBone < 0 || rule.targetBone >= n || rule.srcBoneA < 0 || rule.srcBoneA >= n) continue;
            // Only overwrite if caller did not explicitly author a custom helper rotation
            const Quat& cur = localPose.local[rule.targetBone].r;
            bool isIdentity = (std::fabs(cur.x) < 1e-6f && std::fabs(cur.y) < 1e-6f &&
                               std::fabs(cur.z) < 1e-6f && std::fabs(std::fabs(cur.w) - 1.0f) < 1e-6f);
            if (!isIdentity) continue;

            if (rule.kind == HelperDriverKind::PauldronFollow) {
                localPose.local[rule.targetBone].r = nlerp(Quat::identity(), localPose.local[rule.srcBoneA].r, rule.ratio);
            } else if (rule.kind == HelperDriverKind::ForearmTwistShare) {
                Quat twist = extractTwistAroundAxis(localPose.local[rule.srcBoneA].r, rule.axis);
                localPose.local[rule.targetBone].r = nlerp(Quat::identity(), twist, rule.ratio);
            } else if (rule.kind == HelperDriverKind::SkirtFlareFront && rule.srcBoneB >= 0 && rule.srcBoneB < n) {
                // Measure forward thigh pitch (-X rotation raises thigh toward +Z)
                auto fwdAngle = [](const Quat& q) {
                    Vec3 d = q.rotate({0, -1, 0}); // bind thigh points -Y
                    return std::max(0.0f, detAtan2(d.z, -d.y));
                };
                float ang = std::max(fwdAngle(localPose.local[rule.srcBoneA].r),
                                     fwdAngle(localPose.local[rule.srcBoneB].r));
                localPose.local[rule.targetBone].r = Quat::fromAxisAngle(rule.axis, -ang * rule.ratio);
            } else if (rule.kind == HelperDriverKind::SkirtFlareBack && rule.srcBoneB >= 0 && rule.srcBoneB < n) {
                auto backAngle = [](const Quat& q) {
                    Vec3 d = q.rotate({0, -1, 0});
                    return std::max(0.0f, detAtan2(-d.z, -d.y));
                };
                auto fwdAngle = [](const Quat& q) {
                    Vec3 d = q.rotate({0, -1, 0});
                    return std::max(0.0f, detAtan2(d.z, -d.y));
                };
                float backA = std::max(backAngle(localPose.local[rule.srcBoneA].r),
                                       backAngle(localPose.local[rule.srcBoneB].r));
                float crouchA = 0.45f * std::min(fwdAngle(localPose.local[rule.srcBoneA].r),
                                                 fwdAngle(localPose.local[rule.srcBoneB].r));
                float ang = std::max(backA, crouchA);
                localPose.local[rule.targetBone].r = Quat::fromAxisAngle(rule.axis, +ang * rule.ratio);
            }
        }
    }

    void computeFK(const RigPose& localPoseIn, RigWorldPose& out,
                   bool autoDriveHelpers = true, bool computeSkinning = true) const {
        const size_t n = bones.size();
        RigPose localPose = localPoseIn;
        if (localPose.local.size() < n) {
            size_t old = localPose.local.size();
            localPose.local.resize(n);
            for (size_t i = old; i < n; ++i) localPose.local[i] = {bones[i].bindLocalPos, Quat::identity(), 1.0f};
        }
        if (autoDriveHelpers) {
            driveHelperBones(localPose);
        }

        out.pos.resize(n);
        out.rot.resize(n);
        out.scale.resize(n, 1.0f);
        if (computeSkinning) {
            out.skinDQ.resize(n);
            out.modelMat.resize(n);
            out.skinMat.resize(n);
        }

        const bool useEvalOrder = (evalOrder.size() == n);
        for (size_t ordIdx = 0; ordIdx < n; ++ordIdx) {
            const size_t i = useEvalOrder ? static_cast<size_t>(evalOrder[ordIdx]) : ordIdx;
            const int par = bones[i].parent;
            const float ls = isFiniteF32(localPose.local[i].s) ? localPose.local[i].s : 1.0f;
            if (par < 0) {
                out.pos[i] = localPose.local[i].t;
                out.rot[i] = Quat::normalize(localPose.local[i].r);
                out.scale[i] = ls;
            } else {
                const size_t p = static_cast<size_t>(par);
                out.scale[i] = out.scale[p] * ls;
                out.rot[i] = Quat::normalize(out.rot[p] * localPose.local[i].r);
                out.pos[i] = out.pos[p] + out.rot[p].rotate(localPose.local[i].t * out.scale[p]);
            }
            if (computeSkinning) {
                const Vec3 skinT = out.pos[i] + out.rot[i].rotate(invBindPos[i] * out.scale[i]);
                out.skinDQ[i]   = DualQuat::fromRotTrans(out.rot[i], skinT);
                out.modelMat[i] = Mat34::fromRotTransScale(out.rot[i], out.pos[i], out.scale[i]);
                out.skinMat[i]  = Mat34::fromRotTransScale(out.rot[i], skinT, out.scale[i]);
            }
        }
    }

    // Reference CPU 4-bone antipodal-sign-aligned DQS skinning (exact 1:1 mirror of shaders/skin_dqs.comp!)
    // Automatically uses scale-capable Mat34 LBS when non-unit uniform bone scale is present (A016).
    void skinVerticesCPU(
        const Vec3* bindPos,
        const Vec3* bindNrm,
        const std::array<uint16_t, 4>* joints,
        const std::array<float, 4>* weights,
        size_t vertCount,
        const RigWorldPose& wp,
        std::vector<Vec3>& outPos,
        std::vector<Vec3>& outNrm) const {

        outPos.resize(vertCount);
        outNrm.resize(vertCount);
        const size_t nBones = wp.skinDQ.size();
        bool hasNonUnitScale = false;
        if (wp.scale.size() == nBones && wp.skinMat.size() == nBones) {
            for (size_t b = 0; b < nBones; ++b) {
                if (std::fabs(wp.scale[b] - 1.0f) > 1e-6f) {
                    hasNonUnitScale = true;
                    break;
                }
            }
        }

        if (hasNonUnitScale) {
            for (size_t i = 0; i < vertCount; ++i) {
                Vec3 pAcc{0, 0, 0}, nAcc{0, 0, 0};
                float wSum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    float w = weights[i][k];
                    if (w <= 0.0f) continue;
                    uint16_t bi = joints[i][k];
                    if (bi >= nBones) continue;
                    pAcc += wp.skinMat[bi].transformPoint(bindPos[i]) * w;
                    nAcc += wp.rot[bi].rotate(bindNrm[i]) * w;
                    wSum += w;
                }
                if (wSum <= 0.0f) {
                    outPos[i] = bindPos[i];
                    outNrm[i] = bindNrm[i];
                } else {
                    const float invW = 1.0f / wSum;
                    outPos[i] = pAcc * invW;
                    outNrm[i] = normalize(nAcc);
                }
            }
            return;
        }

        for (size_t i = 0; i < vertCount; ++i) {
            DualQuat bl{{0, 0, 0, 0}, {0, 0, 0, 0}};
            Quat refQ = Quat::identity();
            bool hasRef = false;
            for (int k = 0; k < 4; ++k) {
                float w = weights[i][k];
                if (w <= 0.0f) continue;
                uint16_t bi = joints[i][k];
                if (bi >= nBones) continue;
                const DualQuat& dq = wp.skinDQ[bi];
                if (!hasRef) { refQ = dq.real; hasRef = true; }
                float sgn = (dot(refQ, dq.real) < 0.0f) ? -1.0f : 1.0f;
                bl.real = bl.real + dq.real * (w * sgn);
                bl.dual = bl.dual + dq.dual * (w * sgn);
            }
            if (!hasRef) {
                outPos[i] = bindPos[i];
                outNrm[i] = bindNrm[i];
            } else {
                bl.normalizeInPlace();
                outPos[i] = bl.transformPoint(bindPos[i]);
                outNrm[i] = normalize(bl.transformDir(bindNrm[i]));
            }
        }
    }

    // Standard 32-bone AE-RIG-26+6 humanoid factory
    static SkeletonRig humanoid32(float heightScale = 1.0f) {
        auto S = [&](float x, float y, float z) -> Vec3 { return {x * heightScale, y * heightScale, z * heightScale}; };
        std::vector<std::string> names = {
            "root","hips","spine","spine1","chest","neck","head",
            "clavicle_L","upper_arm_L","forearm_L","hand_L",
            "clavicle_R","upper_arm_R","forearm_R","hand_R","weapon_R",
            "thigh_L","shin_L","foot_L","toe_L",
            "thigh_R","shin_R","foot_R","toe_R",
            "cape_root","shield_L",
            "pauldron_L","pauldron_R","forearm_twist_L","forearm_twist_R","skirt_F","skirt_B"
        };
        std::vector<int> parents = {
            -1, B_ROOT, B_HIPS, B_SPINE, B_SPINE1, B_CHEST, B_NECK,
            B_CHEST, B_CLAVICLE_L, B_UPPER_ARM_L, B_FOREARM_L,
            B_CHEST, B_CLAVICLE_R, B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R,
            B_HIPS, B_THIGH_L, B_SHIN_L, B_FOOT_L,
            B_HIPS, B_THIGH_R, B_SHIN_R, B_FOOT_R,
            B_CHEST, B_FOREARM_L,
            B_CLAVICLE_L, B_CLAVICLE_R, B_FOREARM_L, B_FOREARM_R, B_HIPS, B_HIPS
        };
        std::vector<Vec3> locals = {
            S( 0.000f,  0.000f,  0.000f), S( 0.000f,  0.960f,  0.000f), S( 0.000f,  0.140f,  0.000f),
            S( 0.000f,  0.160f,  0.000f), S( 0.000f,  0.180f,  0.000f), S( 0.000f,  0.160f,  0.010f), S( 0.000f,  0.110f,  0.010f),
            S( 0.090f,  0.120f,  0.000f), S( 0.140f, -0.020f,  0.000f), S( 0.000f, -0.310f,  0.000f), S( 0.000f, -0.280f,  0.000f),
            S(-0.090f,  0.120f,  0.000f), S(-0.140f, -0.020f,  0.000f), S( 0.000f, -0.310f,  0.000f), S( 0.000f, -0.280f,  0.000f), S( 0.000f, -0.050f,  0.040f),
            S( 0.115f,  0.000f,  0.000f), S( 0.000f, -0.450f,  0.000f), S( 0.000f, -0.430f,  0.000f), S( 0.000f, -0.060f,  0.145f),
            S(-0.115f,  0.000f,  0.000f), S( 0.000f, -0.450f,  0.000f), S( 0.000f, -0.430f,  0.000f), S( 0.000f, -0.060f,  0.145f),
            S( 0.000f,  0.140f, -0.140f), S( 0.045f, -0.180f,  0.030f),
            // 6 concentric helpers
            S( 0.140f, -0.020f,  0.000f), S(-0.140f, -0.020f,  0.000f),
            S( 0.000f, -0.145f,  0.000f), S( 0.000f, -0.145f,  0.000f),
            S( 0.000f, -0.072f,  0.135f), S( 0.000f, -0.072f, -0.135f)
        };
        return fromBindHierarchy(names, parents, locals, {}, true);
    }
};

class Skeleton26 {
public:
    std::array<BoneDef, kBoneCount> bones{};
    std::array<Vec3, kBoneCount> invBindPos{};

    static constexpr float kBladeBaseY = 0.14f;
    static constexpr float kBladeTipY  = 1.38f;
    static constexpr float kBladeRadius = 0.09f;

    explicit Skeleton26(float heightScale = 1.0f) {
        auto S = [&](float x, float y, float z) -> Vec3 { return {x * heightScale, y * heightScale, z * heightScale}; };
        bones[B_ROOT]        = {"root",        -1,            S( 0.000f,  0.000f,  0.000f), 0.0f, 180.0f};
        bones[B_HIPS]        = {"hips",        B_ROOT,        S( 0.000f,  0.960f,  0.000f), 0.0f, 180.0f};
        bones[B_SPINE]       = {"spine",       B_HIPS,        S( 0.000f,  0.140f,  0.000f), 0.0f,  60.0f};
        bones[B_SPINE1]      = {"spine1",      B_SPINE,       S( 0.000f,  0.160f,  0.000f), 0.0f,  60.0f};
        bones[B_CHEST]       = {"chest",       B_SPINE1,      S( 0.000f,  0.180f,  0.000f), 0.0f,  60.0f};
        bones[B_NECK]        = {"neck",        B_CHEST,       S( 0.000f,  0.160f,  0.010f), 0.0f,  65.0f};
        bones[B_HEAD]        = {"head",        B_NECK,        S( 0.000f,  0.110f,  0.010f), 0.0f,  65.0f};
        bones[B_CLAVICLE_L]  = {"clavicle_L",  B_CHEST,       S( 0.090f,  0.120f,  0.000f), 0.0f,  55.0f};
        bones[B_UPPER_ARM_L] = {"upper_arm_L", B_CLAVICLE_L,  S( 0.140f, -0.020f,  0.000f), 0.0f, 170.0f};
        bones[B_FOREARM_L]   = {"forearm_L",   B_UPPER_ARM_L, S( 0.000f, -0.310f,  0.000f), 6.0f, 145.0f};
        bones[B_HAND_L]      = {"hand_L",      B_FOREARM_L,   S( 0.000f, -0.280f,  0.000f), 0.0f,  95.0f};
        bones[B_CLAVICLE_R]  = {"clavicle_R",  B_CHEST,       S(-0.090f,  0.120f,  0.000f), 0.0f,  55.0f};
        bones[B_UPPER_ARM_R] = {"upper_arm_R", B_CLAVICLE_R,  S(-0.140f, -0.020f,  0.000f), 0.0f, 170.0f};
        bones[B_FOREARM_R]   = {"forearm_R",   B_UPPER_ARM_R, S( 0.000f, -0.310f,  0.000f), 6.0f, 145.0f};
        bones[B_HAND_R]      = {"hand_R",      B_FOREARM_R,   S( 0.000f, -0.280f,  0.000f), 0.0f,  95.0f};
        bones[B_WEAPON_R]    = {"weapon_R",    B_HAND_R,      S( 0.000f, -0.050f,  0.040f), 0.0f, 180.0f};
        bones[B_THIGH_L]     = {"thigh_L",     B_HIPS,        S( 0.115f,  0.000f,  0.000f), 0.0f, 140.0f};
        bones[B_SHIN_L]      = {"shin_L",      B_THIGH_L,     S( 0.000f, -0.450f,  0.000f), 6.0f, 140.0f};
        bones[B_FOOT_L]      = {"foot_L",      B_SHIN_L,      S( 0.000f, -0.430f,  0.000f), 0.0f,  85.0f};
        bones[B_TOE_L]       = {"toe_L",       B_FOOT_L,      S( 0.000f, -0.060f,  0.145f), 0.0f,  75.0f};
        bones[B_THIGH_R]     = {"thigh_R",     B_HIPS,        S(-0.115f,  0.000f,  0.000f), 0.0f, 140.0f};
        bones[B_SHIN_R]      = {"shin_R",      B_THIGH_R,     S( 0.000f, -0.450f,  0.000f), 6.0f, 140.0f};
        bones[B_FOOT_R]      = {"foot_R",      B_SHIN_R,      S( 0.000f, -0.430f,  0.000f), 0.0f,  85.0f};
        bones[B_TOE_R]       = {"toe_R",       B_FOOT_R,      S( 0.000f, -0.060f,  0.145f), 0.0f,  75.0f};
        bones[B_CAPE_ROOT]   = {"cape_root",   B_CHEST,       S( 0.000f,  0.140f, -0.140f), 0.0f, 180.0f};
        bones[B_SHIELD_L]    = {"shield_L",    B_FOREARM_L,   S( 0.045f, -0.180f,  0.030f), 0.0f, 180.0f};

        Pose bp = bindPose();
        WorldPose wp;
        computeFK(bp, wp, false);
        for (int i = 0; i < kBoneCount; ++i) invBindPos[i] = -wp.pos[i];
    }

    Pose bindPose() const {
        Pose p;
        for (int i = 0; i < kBoneCount; ++i) {
            p.local[i] = {bones[i].bindLocalPos, Quat::identity(), 1.0f};
        }
        return p;
    }

    void computeFK(const Pose& localPose, WorldPose& out, bool computeSkinning = true) const {
        for (int i = 0; i < kBoneCount; ++i) {
            const int par = bones[i].parent;
            const float ls = isFiniteF32(localPose.local[i].s) ? localPose.local[i].s : 1.0f;
            if (par < 0) {
                out.pos[i] = localPose.local[i].t;
                out.rot[i] = Quat::normalize(localPose.local[i].r);
                out.scale[i] = ls;
            } else {
                out.scale[i] = out.scale[par] * ls;
                out.rot[i] = Quat::normalize(out.rot[par] * localPose.local[i].r);
                out.pos[i] = out.pos[par] + out.rot[par].rotate(localPose.local[i].t * out.scale[par]);
            }
            if (computeSkinning) {
                const Vec3 skinT = out.pos[i] + out.rot[i].rotate(invBindPos[i] * out.scale[i]);
                out.skinDQ[i] = DualQuat::fromRotTrans(out.rot[i], skinT);
                out.modelMat[i] = Mat34::fromRotTransScale(out.rot[i], out.pos[i], out.scale[i]);
            }
        }
    }

    static WeaponBladeSegment computeBladeSegment(const WorldPose& wp) {
        const Vec3& p = wp.pos[B_WEAPON_R];
        const Quat& r = wp.rot[B_WEAPON_R];
        return {p, p + r.rotate({0.0f, kBladeBaseY, 0.0f}), p + r.rotate({0.0f, kBladeTipY, 0.0f}), kBladeRadius};
    }

    float thighLen() const { return length(bones[B_SHIN_L].bindLocalPos); }
    float shinLen()  const { return length(bones[B_FOOT_L].bindLocalPos); }
    float ankleHeight() const { return 0.080f * (thighLen() / 0.450f); }
};

class QuadrupedSkeleton {
public:
    std::array<BoneDef, kBoneCount> bones{};
    std::array<Vec3, kBoneCount> invBindPos{};

    explicit QuadrupedSkeleton(float heightM = 1.15f) {
        const float H = heightM;
        bones[Q_ROOT]     = {"root",     -1,         { 0.0f,  0.0f,       0.0f},     0, 180};
        bones[Q_PELVIS]   = {"pelvis",   Q_ROOT,     { 0.0f,  0.72f*H,    -0.46f*H},  0, 180};
        bones[Q_SPINE]    = {"spine",    Q_PELVIS,   { 0.0f,  0.02f*H,     0.46f*H}, 0,  55};
        bones[Q_CHEST]    = {"chest",    Q_SPINE,    { 0.0f,  0.03f*H,     0.48f*H}, 0,  55};
        bones[Q_NECK]     = {"neck",     Q_CHEST,    { 0.0f,  0.09f*H,     0.24f*H}, 0,  65};
        bones[Q_HEAD]     = {"head",     Q_NECK,     { 0.0f,  0.08f*H,     0.22f*H}, 0,  65};
        bones[Q_JAW]      = {"jaw",      Q_HEAD,     { 0.0f, -0.08f*H,     0.10f*H}, 0,  55};
        bones[Q_TAIL0]    = {"tail0",    Q_PELVIS,   { 0.0f,  0.02f*H,    -0.18f*H}, 0,  80};
        bones[Q_TAIL1]    = {"tail1",    Q_TAIL0,    { 0.0f, -0.08f*H,    -0.28f*H}, 0,  80};
        bones[Q_TAIL2]    = {"tail2",    Q_TAIL1,    { 0.0f, -0.10f*H,    -0.28f*H}, 0,  80};

        bones[Q_FL_UPPER] = {"fl_upper", Q_CHEST,    { 0.23f*H, -0.06f*H,  0.00f},   0, 140};
        bones[Q_FL_LOWER] = {"fl_lower", Q_FL_UPPER, { 0.00f,   -0.34f*H, -0.03f*H}, 6, 135};
        bones[Q_FL_PAW]   = {"fl_paw",   Q_FL_LOWER, { 0.00f,   -0.31f*H,  0.05f*H}, 0,  85};
        bones[Q_FL_TOE]   = {"fl_toe",   Q_FL_PAW,   { 0.00f,   -0.03f*H,  0.09f*H}, 0,  60};

        bones[Q_FR_UPPER] = {"fr_upper", Q_CHEST,    {-0.23f*H, -0.06f*H,  0.00f},   0, 140};
        bones[Q_FR_LOWER] = {"fr_lower", Q_FR_UPPER, { 0.00f,   -0.34f*H, -0.03f*H}, 6, 135};
        bones[Q_FR_PAW]   = {"fr_paw",   Q_FR_LOWER, { 0.00f,   -0.31f*H,  0.05f*H}, 0,  85};
        bones[Q_FR_TOE]   = {"fr_toe",   Q_FR_PAW,   { 0.00f,   -0.03f*H,  0.09f*H}, 0,  60};

        bones[Q_BL_UPPER] = {"bl_upper", Q_PELVIS,   { 0.23f*H, -0.04f*H,  0.00f},   0, 140};
        bones[Q_BL_LOWER] = {"bl_lower", Q_BL_UPPER, { 0.00f,   -0.34f*H, -0.06f*H}, 6, 135};
        bones[Q_BL_PAW]   = {"bl_paw",   Q_BL_LOWER, { 0.00f,   -0.29f*H,  0.04f*H}, 0,  85};
        bones[Q_BL_TOE]   = {"bl_toe",   Q_BL_PAW,   { 0.00f,   -0.03f*H,  0.09f*H}, 0,  60};

        bones[Q_BR_UPPER] = {"br_upper", Q_PELVIS,   {-0.23f*H, -0.04f*H,  0.00f},   0, 140};
        bones[Q_BR_LOWER] = {"br_lower", Q_BR_UPPER, { 0.00f,   -0.34f*H, -0.06f*H}, 6, 135};
        bones[Q_BR_PAW]   = {"br_paw",   Q_BR_LOWER, { 0.00f,   -0.29f*H,  0.04f*H}, 0,  85};
        bones[Q_BR_TOE]   = {"br_toe",   Q_BR_PAW,   { 0.00f,   -0.03f*H,  0.09f*H}, 0,  60};

        Pose bp = bindPose();
        WorldPose wp;
        computeFK(bp, wp, false);
        for (int i = 0; i < kBoneCount; ++i) invBindPos[i] = -wp.pos[i];
    }

    Pose bindPose() const {
        Pose p;
        for (int i = 0; i < kBoneCount; ++i) p.local[i] = {bones[i].bindLocalPos, Quat::identity(), 1.0f};
        return p;
    }

    void computeFK(const Pose& localPose, WorldPose& out, bool computeSkinning = true) const {
        for (int i = 0; i < kBoneCount; ++i) {
            const int par = bones[i].parent;
            const float ls = isFiniteF32(localPose.local[i].s) ? localPose.local[i].s : 1.0f;
            if (par < 0) {
                out.pos[i] = localPose.local[i].t;
                out.rot[i] = Quat::normalize(localPose.local[i].r);
                out.scale[i] = ls;
            } else {
                out.scale[i] = out.scale[par] * ls;
                out.rot[i] = Quat::normalize(out.rot[par] * localPose.local[i].r);
                out.pos[i] = out.pos[par] + out.rot[par].rotate(localPose.local[i].t * out.scale[par]);
            }
            if (computeSkinning) {
                const Vec3 skinT = out.pos[i] + out.rot[i].rotate(invBindPos[i] * out.scale[i]);
                out.skinDQ[i] = DualQuat::fromRotTrans(out.rot[i], skinT);
                out.modelMat[i] = Mat34::fromRotTransScale(out.rot[i], out.pos[i], out.scale[i]);
            }
        }
    }

    float upperLen(int bLower) const { return length(bones[bLower].bindLocalPos); }
    float lowerLen(int bPaw)   const { return length(bones[bPaw].bindLocalPos); }
    float pawHeight()          const { return 0.055f; }
};

} // namespace ae::anim
