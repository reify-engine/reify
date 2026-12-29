#include "ae/geo/qa_gate.hpp"
#include "ae/geo/manifold_retopo.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace ae::geo {

namespace {

using Clock = std::chrono::steady_clock;

inline uint64_t edgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

struct BvhNode {
    AABB box;
    int left = -1, right = -1;
    uint32_t first = 0, count = 0;
    bool isLeaf() const { return count > 0; }
};

struct TriBvh {
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> triOrder;
    std::vector<AABB> triBoxes;
    std::vector<Vec3> triCentroids;

    void build(const std::vector<Vec3>& verts, const std::vector<uint32_t>& indices) {
        uint32_t nTris = static_cast<uint32_t>(indices.size() / 3);
        nodes.clear();
        triOrder.resize(nTris);
        triBoxes.resize(nTris);
        triCentroids.resize(nTris);
        for (uint32_t t = 0; t < nTris; ++t) {
            triOrder[t] = t;
            AABB b;
            b.expand(verts[indices[3*t]]);
            b.expand(verts[indices[3*t+1]]);
            b.expand(verts[indices[3*t+2]]);
            triBoxes[t] = b;
            triCentroids[t] = b.centroid();
        }
        if (nTris == 0) return;
        nodes.reserve(nTris * 2);
        buildNode(0, nTris);
    }

    int buildNode(uint32_t first, uint32_t count) {
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({});
        AABB box, cBox;
        for (uint32_t i = first; i < first + count; ++i) {
            box.expand(triBoxes[triOrder[i]]);
            cBox.expand(triCentroids[triOrder[i]]);
        }
        nodes[idx].box = box;
        if (count <= 4) {
            nodes[idx].first = first;
            nodes[idx].count = count;
            return idx;
        }
        Vec3 ext = cBox.hi - cBox.lo;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;
        float mid = 0.5f * (cBox.lo[axis] + cBox.hi[axis]);
        auto it = std::partition(triOrder.begin() + first, triOrder.begin() + first + count,
                                 [&](uint32_t t) { return triCentroids[t][axis] < mid; });
        uint32_t lCnt = static_cast<uint32_t>(it - (triOrder.begin() + first));
        if (lCnt == 0 || lCnt == count) lCnt = count / 2;
        int l = buildNode(first, lCnt);
        int r = buildNode(first + lCnt, count - lCnt);
        nodes[idx].left = l;
        nodes[idx].right = r;
        return idx;
    }

    template <typename Fn>
    void querySelf(Fn&& fn) const {
        if (!nodes.empty()) traverseSelf(0, fn);
    }
    template <typename Fn>
    void queryAgainst(const TriBvh& o, Fn&& fn) const {
        if (!nodes.empty() && !o.nodes.empty()) traversePair(0, o, 0, fn);
    }

private:
    template <typename Fn>
    void traverseSelf(int idx, Fn& fn) const {
        const auto& n = nodes[idx];
        if (n.isLeaf()) {
            for (uint32_t i = 0; i < n.count; ++i)
                for (uint32_t j = i + 1; j < n.count; ++j) {
                    uint32_t ta = triOrder[n.first + i], tb = triOrder[n.first + j];
                    if (triBoxes[ta].overlaps(triBoxes[tb])) fn(ta, tb);
                }
            return;
        }
        traverseSelf(n.left, fn);
        traverseSelf(n.right, fn);
        traverseCross(n.left, n.right, fn);
    }

    template <typename Fn>
    void traverseCross(int a, int b, Fn& fn) const {
        const auto& na = nodes[a];
        const auto& nb = nodes[b];
        if (!na.box.overlaps(nb.box)) return;
        if (na.isLeaf() && nb.isLeaf()) {
            for (uint32_t i = 0; i < na.count; ++i) {
                uint32_t ta = triOrder[na.first + i];
                for (uint32_t j = 0; j < nb.count; ++j) {
                    uint32_t tb = triOrder[nb.first + j];
                    if (triBoxes[ta].overlaps(triBoxes[tb])) fn(ta, tb);
                }
            }
            return;
        }
        if (na.isLeaf()) { traverseCross(a, nb.left, fn); traverseCross(a, nb.right, fn); }
        else if (nb.isLeaf()) { traverseCross(na.left, b, fn); traverseCross(na.right, b, fn); }
        else {
            traverseCross(na.left, nb.left, fn); traverseCross(na.left, nb.right, fn);
            traverseCross(na.right, nb.left, fn); traverseCross(na.right, nb.right, fn);
        }
    }

    template <typename Fn>
    void traversePair(int a, const TriBvh& o, int b, Fn& fn) const {
        const auto& na = nodes[a];
        const auto& nb = o.nodes[b];
        if (!na.box.overlaps(nb.box)) return;
        if (na.isLeaf() && nb.isLeaf()) {
            for (uint32_t i = 0; i < na.count; ++i) {
                uint32_t ta = triOrder[na.first + i];
                for (uint32_t j = 0; j < nb.count; ++j) {
                    uint32_t tb = o.triOrder[nb.first + j];
                    if (triBoxes[ta].overlaps(o.triBoxes[tb])) fn(ta, tb);
                }
            }
            return;
        }
        if (na.isLeaf()) { traversePair(a, o, nb.left, fn); traversePair(a, o, nb.right, fn); }
        else if (nb.isLeaf()) { traversePair(na.left, o, b, fn); traversePair(na.right, o, b, fn); }
        else {
            traversePair(na.left, o, nb.left, fn); traversePair(na.left, o, nb.right, fn);
            traversePair(na.right, o, nb.left, fn); traversePair(na.right, o, nb.right, fn);
        }
    }
};

} // namespace

EvaluatedPose evaluatePose(const RiggedCharacter& ch, const PoseSpec& pose) {
    const size_t nb = ch.bones.size();
    EvaluatedPose ep;
    ep.boneWorld.resize(nb);
    ep.skinDelta.resize(nb);
    ep.skinMatrices.resize(nb);
    ep.skinDualQuats.resize(nb);

    for (size_t i = 0; i < nb; ++i) {
        const auto& b = ch.bones[i];
        Quat lr = (i < pose.localRotations.size()) ? pose.localRotations[i] : Quat::identity();
        Vec3 lp = (b.parent < 0) ? (b.bindWorldPos + pose.rootTranslation) : b.localOffset;
        Transform local{Quat::normalize(lr), lp};
        ep.boneWorld[i] = (b.parent < 0) ? local : (ep.boneWorld[b.parent] * local);

        Transform invBind{Quat::identity(), -b.bindWorldPos};
        ep.skinDelta[i] = ep.boneWorld[i] * invBind;
        ep.skinMatrices[i] = Mat3x4::fromTransform(ep.skinDelta[i]);
        ep.skinDualQuats[i] = DualQuat::fromTransform(ep.skinDelta[i]);
    }

    ep.socketWorld.resize(ch.sockets.size());
    for (size_t i = 0; i < ch.sockets.size(); ++i) {
        const auto& s = ch.sockets[i];
        ep.socketWorld[i] = (s.parentBone >= 0 && s.parentBone < static_cast<int>(nb))
            ? (ep.boneWorld[s.parentBone] * s.localTransform) : s.localTransform;
    }
    return ep;
}

void skinMesh(const RiggedCharacter& ch, const EvaluatedPose& ep, SkinMode mode,
              std::vector<Vec3>& outPos, std::vector<Vec3>& outNrm) {
    const size_t nv = ch.bodyMesh.vertCount();
    outPos.resize(nv);
    outNrm.resize(nv);

    if (mode == SkinMode::LBS) {
        for (size_t i = 0; i < nv; ++i) {
            const Vec3& p0 = ch.bodyMesh.positions[i];
            const Vec3& n0 = ch.bodyMesh.normals[i];
            Vec3 p{0, 0, 0}, n{0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                uint8_t w8 = ch.skin.weights[i][k];
                if (w8 == 0) continue;
                float w = w8 / 255.0f;
                uint8_t bi = ch.skin.joints[i][k];
                if (bi >= ep.skinMatrices.size()) continue;
                p += ep.skinMatrices[bi].applyPoint(p0) * w;
                n += ep.skinMatrices[bi].applyDir(n0) * w;
            }
            outPos[i] = p;
            outNrm[i] = normalize(n);
        }
    } else {
        for (size_t i = 0; i < nv; ++i) {
            const Vec3& p0 = ch.bodyMesh.positions[i];
            const Vec3& n0 = ch.bodyMesh.normals[i];
            DualQuat blended{{0,0,0,0}, {0,0,0,0}};
            Quat refQ = Quat::identity();
            bool hasRef = false;
            for (int k = 0; k < 4; ++k) {
                uint8_t w8 = ch.skin.weights[i][k];
                if (w8 == 0) continue;
                float w = w8 / 255.0f;
                uint8_t bi = ch.skin.joints[i][k];
                if (bi >= ep.skinDualQuats.size()) continue;
                const DualQuat& dq = ep.skinDualQuats[bi];
                if (!hasRef) { refQ = dq.real; hasRef = true; }
                float sgn = (dot(refQ, dq.real) < 0.0f) ? -1.0f : 1.0f;
                blended.real = blended.real + dq.real * (w * sgn);
                blended.dual = blended.dual + dq.dual * (w * sgn);
            }
            if (!hasRef) { outPos[i] = p0; outNrm[i] = n0; }
            else {
                blended.normalizeInPlace();
                outPos[i] = blended.applyPoint(p0);
                outNrm[i] = normalize(blended.applyDir(n0));
            }
        }
    }
}

std::vector<PoseSpec> buildHumanoidStressPoses(const RiggedCharacter& ch) {
    const int nb = static_cast<int>(ch.bones.size());
    if (nb < 26) return {};
    auto empty = [&](const std::string& name, const std::string& desc) {
        PoseSpec p;
        p.name = name;
        p.description = desc;
        p.localRotations.assign(nb, Quat::identity());
        return p;
    };

    Vec3 armAxisR = normalize(ch.bones[HB_HAND_R].bindWorldPos - ch.bones[HB_FOREARM_R].bindWorldPos);
    Vec3 armAxisL = normalize(ch.bones[HB_HAND_L].bindWorldPos - ch.bones[HB_FOREARM_L].bindWorldPos);

    std::vector<PoseSpec> suite;
    suite.push_back(empty("rest_a_pose", "Bind A-pose baseline"));

    {
        auto p = empty("t_to_a_drop", "Arms dropped toward sides (tests arm-torso clip)");
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, -36.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, +36.0f * kDeg2Rad);
        p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 1, 0}, +14.0f * kDeg2Rad);
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, -14.0f * kDeg2Rad);
        // Helper pauldron follows 50% of upper arm drop
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 0, 1}, -18.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 0, 1}, +18.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    {
        auto p = empty("arm_raise_150", "Arms raised overhead (tests shoulder stretch & pauldron clearance)");
        p.localRotations[HB_CLAVICLE_L]  = Quat::fromAxisAngle({0, 0, 1}, +18.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, +92.0f * kDeg2Rad);
        p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 0, 1}, +15.0f * kDeg2Rad);
        p.localRotations[HB_CLAVICLE_R]  = Quat::fromAxisAngle({0, 0, 1}, -18.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, -92.0f * kDeg2Rad);
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 0, 1}, -15.0f * kDeg2Rad);
        // Helper pauldron elevates 55% cleanly out of neck/chest
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 0, 1}, +50.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 0, 1}, -50.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    {
        auto p = empty("forearm_twist_150", "150 deg axial twist on wrists/forearms (LBS vs DQS)");
        if (nb >= HB_COUNT) {
            // Helper forearm_twist absorbs 50% of 150-deg twist (75 deg) and hand takes remaining 75 deg!
            p.localRotations[HB_FOREARM_TWIST_R] = Quat::fromAxisAngle(armAxisR, +75.0f * kDeg2Rad);
            p.localRotations[HB_HAND_R]          = Quat::fromAxisAngle(armAxisR, +150.0f * kDeg2Rad);
            p.localRotations[HB_FOREARM_TWIST_L] = Quat::fromAxisAngle(armAxisL, -75.0f * kDeg2Rad);
            p.localRotations[HB_HAND_L]          = Quat::fromAxisAngle(armAxisL, -150.0f * kDeg2Rad);
        } else {
            p.localRotations[HB_HAND_R] = Quat::fromAxisAngle(armAxisR, +150.0f * kDeg2Rad);
            p.localRotations[HB_HAND_L] = Quat::fromAxisAngle(armAxisL, -150.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    {
        auto p = empty("diag_arc", "Diagonal cross-body arm sweep across front");
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({0, 1, 0}, +20.0f * kDeg2Rad);
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(
            Quat::fromAxisAngle({0, 1, 0}, +52.0f * kDeg2Rad) *
            Quat::fromAxisAngle({0, 0, 1}, -25.0f * kDeg2Rad));
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, +30.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 1, 0}, -32.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 1, 0}, +26.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 1, 0}, -16.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    {
        auto p = empty("deep_crouch", "Deep crouch (hip 65 deg, knee 98 deg, spine lean)");
        p.rootTranslation = {0.0f, -0.30f * (ch.heightM / 1.80f), 0.0f};
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({1, 0, 0}, +12.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +12.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -65.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +98.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -12.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -65.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +98.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 1, 0}, -28.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 1, 0}, +28.0f * kDeg2Rad);
        // Helper skirt_F flares outward cleanly to clear raised thighs!
        if (nb >= HB_COUNT) {
            p.localRotations[HB_SKIRT_F] = Quat::fromAxisAngle({1, 0, 0}, -42.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B] = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    {
        auto p = empty("sprint_stride", "Full sprint opposing arm/leg stride");
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, -52.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +64.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, +42.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +58.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -28.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({0, 1, 0}, +36.0f * kDeg2Rad));
        p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +28.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({0, 1, 0}, +38.0f * kDeg2Rad));
        if (nb >= HB_COUNT) {
            p.localRotations[HB_SKIRT_F] = Quat::fromAxisAngle({1, 0, 0}, -32.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B] = Quat::fromAxisAngle({1, 0, 0}, +30.0f * kDeg2Rad);
        }
        suite.push_back(p);
    }
    return suite;
}

// 8 strictly separated unseen holdout extreme poses (P1-06: NEVER used during rigging calibration!)
std::vector<PoseSpec> buildHumanoidUnseenHoldoutPoses(const RiggedCharacter& ch) {
    const int nb = static_cast<int>(ch.bones.size());
    if (nb < 26) return {};
    auto empty = [&](const std::string& name, const std::string& desc) {
        PoseSpec p;
        p.name = name;
        p.description = desc;
        p.localRotations.assign(nb, Quat::identity());
        return p;
    };

    Vec3 armAxisR = normalize(ch.bones[HB_HAND_R].bindWorldPos - ch.bones[HB_FOREARM_R].bindWorldPos);
    Vec3 armAxisL = normalize(ch.bones[HB_HAND_L].bindWorldPos - ch.bones[HB_FOREARM_L].bindWorldPos);

    std::vector<PoseSpec> suite;

    // 1..4: Unseen deep crouch knee progression (110, 120, 130, 135 deg)
    const float kneeAngles[4] = {110.0f, 120.0f, 130.0f, 135.0f};
    for (float kd : kneeAngles) {
        auto p = empty("unseen_knee_" + std::to_string(static_cast<int>(kd)),
                       "Unseen holdout deep crouch with " + std::to_string(static_cast<int>(kd)) + " deg knees");
        p.rootTranslation = {0.0f, -0.30f * (ch.heightM / 1.80f), 0.0f};
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({1, 0, 0}, +12.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +12.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -65.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +kd * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -12.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -65.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +kd * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 1, 0}, -28.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 1, 0}, +28.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_SKIRT_F] = Quat::fromAxisAngle({1, 0, 0}, -44.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B] = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
        }
        suite.push_back(std::move(p));
    }

    // 5. Unseen compound 155-deg overhead cleave + twisted lunge
    {
        auto p = empty("unseen_overhead_reach_155", "155 deg overhead arm raise + torso twist + deep front lunge");
        p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -16.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -10.0f * kDeg2Rad));
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, -14.0f * kDeg2Rad);
        p.localRotations[HB_CLAVICLE_R]  = Quat::fromAxisAngle({0, 0, 1}, -19.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, -98.0f * kDeg2Rad);
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 0, 1}, -16.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, +78.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, -56.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +124.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, +38.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +64.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 0, 1}, -54.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 0, 1}, +42.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_F]    = Quat::fromAxisAngle({1, 0, 0}, -36.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B]    = Quat::fromAxisAngle({1, 0, 0}, +28.0f * kDeg2Rad);
        }
        suite.push_back(std::move(p));
    }

    // 6. Unseen low diagonal stance (125 deg crouch + 135 deg wrist twist + diagonal cross reach)
    {
        auto p = empty("unseen_low_diag_stance", "125 deg crouch + 135 deg forearm twist + diagonal cross reach");
        p.rootTranslation = {0.0f, -0.26f * (ch.heightM / 1.80f), 0.0f};
        p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad));
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, +16.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +10.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -62.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +125.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -10.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -58.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +125.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +42.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({0, 0, 1}, -18.0f * kDeg2Rad));
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, +24.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 1, 0}, -32.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_R]      = Quat::fromAxisAngle({0, 1, 0}, +22.0f * kDeg2Rad);
            p.localRotations[HB_FOREARM_TWIST_R] = Quat::fromAxisAngle(armAxisR, +67.5f * kDeg2Rad);
            p.localRotations[HB_HAND_R]          = Quat::fromAxisAngle(armAxisR, +135.0f * kDeg2Rad);
            p.localRotations[HB_FOREARM_TWIST_L] = Quat::fromAxisAngle(armAxisL, -60.0f * kDeg2Rad);
            p.localRotations[HB_HAND_L]          = Quat::fromAxisAngle(armAxisL, -120.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_F]         = Quat::fromAxisAngle({1, 0, 0}, -40.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B]         = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
        }
        suite.push_back(std::move(p));
    }

    // 7. Unseen spinning backarc (42 deg compound torso twist + 122 deg arm sweep + 118 deg lead knee)
    {
        auto p = empty("unseen_spinning_backarc", "42 deg compound torso twist + high arm sweep + 118 deg lead knee");
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({0, 1, 0}, +22.0f * kDeg2Rad);
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, +20.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +48.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({0, 0, 1}, -36.0f * kDeg2Rad));
        p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, +26.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -36.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({0, 0, 1}, +24.0f * kDeg2Rad));
        p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, -54.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +118.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, +34.0f * kDeg2Rad);
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +62.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 1, 0}, +24.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 1, 0}, -18.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_F]    = Quat::fromAxisAngle({1, 0, 0}, -34.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B]    = Quat::fromAxisAngle({1, 0, 0}, +26.0f * kDeg2Rad);
        }
        suite.push_back(std::move(p));
    }

    // 8. Unseen heavy landing impact (132 deg front knee / 128 deg rear knee + 28 deg forward spine lean)
    {
        auto p = empty("unseen_landing_impact", "132/128 deg asymmetric landing crouch + forward lean + trailing arms");
        p.rootTranslation = {0.0f, -0.32f * (ch.heightM / 1.80f), 0.0f};
        p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({1, 0, 0}, +16.0f * kDeg2Rad);
        p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({1, 0, 0}, +12.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +13.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -68.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +132.0f * kDeg2Rad);
        p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -13.0f * kDeg2Rad) *
                                                           Quat::fromAxisAngle({1, 0, 0}, -64.0f * kDeg2Rad));
        p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +128.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, -30.0f * kDeg2Rad);
        p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, +30.0f * kDeg2Rad);
        if (nb >= HB_COUNT) {
            p.localRotations[HB_PAULDRON_L] = Quat::fromAxisAngle({0, 0, 1}, -15.0f * kDeg2Rad);
            p.localRotations[HB_PAULDRON_R] = Quat::fromAxisAngle({0, 0, 1}, +15.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_F]    = Quat::fromAxisAngle({1, 0, 0}, -44.0f * kDeg2Rad);
            p.localRotations[HB_SKIRT_B]    = Quat::fromAxisAngle({1, 0, 0}, +20.0f * kDeg2Rad);
        }
        suite.push_back(std::move(p));
    }

    return suite;
}

std::vector<PoseSpec> buildQuadrupedStressPoses(const RiggedCharacter& ch) {
    const int nb = static_cast<int>(ch.bones.size());
    if (nb < QB_COUNT) return {};
    auto empty = [&](const std::string& name, const std::string& desc) {
        PoseSpec p; p.name = name; p.description = desc; p.localRotations.assign(nb, Quat::identity()); return p;
    };
    std::vector<PoseSpec> suite;
    suite.push_back(empty("quad_bind_stand", "4-leg standing neutral bind"));
    {
        auto p = empty("quad_gallop_stride", "Full gallop asymmetric 4-leg stride + spine flex");
        p.localRotations[QB_SPINE]    = Quat::fromAxisAngle({1, 0, 0}, +10.0f * kDeg2Rad);
        p.localRotations[QB_NECK]     = Quat::fromAxisAngle({1, 0, 0}, -14.0f * kDeg2Rad);
        p.localRotations[QB_FL_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -38.0f * kDeg2Rad);
        p.localRotations[QB_FL_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +32.0f * kDeg2Rad);
        p.localRotations[QB_FR_UPPER] = Quat::fromAxisAngle({1, 0, 0}, +26.0f * kDeg2Rad);
        p.localRotations[QB_FR_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
        p.localRotations[QB_BL_UPPER] = Quat::fromAxisAngle({1, 0, 0}, +32.0f * kDeg2Rad);
        p.localRotations[QB_BL_LOWER] = Quat::fromAxisAngle({1, 0, 0}, -28.0f * kDeg2Rad);
        p.localRotations[QB_BR_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -30.0f * kDeg2Rad);
        p.localRotations[QB_BR_LOWER] = Quat::fromAxisAngle({1, 0, 0}, -22.0f * kDeg2Rad);
        p.localRotations[QB_TAIL0]    = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
        p.localRotations[QB_TAIL1]    = Quat::fromAxisAngle({0, 1, 0}, +24.0f * kDeg2Rad);
        suite.push_back(p);
    }
    {
        auto p = empty("quad_pounce_crouch", "Predator crouch ready to leap");
        p.rootTranslation = {0.0f, -0.18f, 0.0f};
        p.localRotations[QB_CHEST]    = Quat::fromAxisAngle({1, 0, 0}, +12.0f * kDeg2Rad);
        p.localRotations[QB_NECK]     = Quat::fromAxisAngle({1, 0, 0}, -20.0f * kDeg2Rad);
        p.localRotations[QB_FL_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -32.0f * kDeg2Rad);
        p.localRotations[QB_FL_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +48.0f * kDeg2Rad);
        p.localRotations[QB_FR_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -32.0f * kDeg2Rad);
        p.localRotations[QB_FR_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +48.0f * kDeg2Rad);
        p.localRotations[QB_BL_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -36.0f * kDeg2Rad);
        p.localRotations[QB_BL_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +52.0f * kDeg2Rad);
        p.localRotations[QB_BR_UPPER] = Quat::fromAxisAngle({1, 0, 0}, -36.0f * kDeg2Rad);
        p.localRotations[QB_BR_LOWER] = Quat::fromAxisAngle({1, 0, 0}, +52.0f * kDeg2Rad);
        suite.push_back(p);
    }
    {
        auto p = empty("quad_turn_roar", "Lateral spine turn + head roar + tail sweep");
        p.localRotations[QB_SPINE] = Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad);
        p.localRotations[QB_CHEST] = Quat::fromAxisAngle({0, 1, 0}, +16.0f * kDeg2Rad);
        p.localRotations[QB_NECK]  = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad) *
                                                     Quat::fromAxisAngle({1, 0, 0}, -18.0f * kDeg2Rad));
        p.localRotations[QB_TAIL0] = Quat::fromAxisAngle({0, 1, 0}, -28.0f * kDeg2Rad);
        p.localRotations[QB_TAIL1] = Quat::fromAxisAngle({0, 1, 0}, -28.0f * kDeg2Rad);
        suite.push_back(p);
    }
    return suite;
}

StaticAuditReport runStaticAudit(const RiggedCharacter& ch, const std::vector<SdfNode>* sdfNodes) {
    StaticAuditReport r{};
    const size_t nBones = ch.bones.size();
    const uint32_t nV = ch.bodyMesh.vertCount();

    if (nBones > 0) {
        if (ch.skin.weights.size() != nV || ch.skin.joints.size() != nV) {
            r.zeroWeightVerts = static_cast<int>(nV);
        } else {
            for (uint32_t i = 0; i < nV; ++i) {
                int sum = 0;
                bool badBone = false;
                for (int k = 0; k < 4; ++k) {
                    sum += ch.skin.weights[i][k];
                    if (ch.skin.weights[i][k] > 0 && ch.skin.joints[i][k] >= nBones) badBone = true;
                }
                if (sum == 0) r.zeroWeightVerts++;
                else if (sum != 255) r.unnormalizedWeightVerts++;
                if (badBone) r.invalidBoneIndexVerts++;
            }
        }
    }

    StaticTopoAudit topo = auditStaticTopology(ch.bodyMesh, sdfNodes, true);
    r.nonManifoldEdges = topo.nonManifoldEdges;
    r.openEdges = topo.openEdges;
    r.degenerateTris = topo.degenerateTris;
    r.invertedNormalTris = topo.invertedNormalTris;
    r.adjacentInconsistentEdges = topo.adjacentInconsistentEdges;
    r.invertedVolumeComponents = topo.invertedVolumeComponents;
    r.totalSignedVolume = topo.totalSignedVolume;
    r.selfIntersectingTriPairs = topo.selfIntersectingTriPairs;
    r.sdfOutwardChecked = topo.sdfOutwardChecked;
    r.sdfOutwardAgreementRatio = topo.sdfOutwardAgreementRatio;
    return r;
}

FullQaReport runFullQaGate(
    const RiggedCharacter& ch,
    const std::vector<PoseSpec>& poses,
    SkinMode mode,
    bool excludeGripContractFaces,
    const QaThresholds& thresh,
    const std::vector<SdfNode>* sdfNodes) {

    auto tAll0 = Clock::now();
    FullQaReport rep;
    rep.assetName = ch.name;
    rep.skinMode = (mode == SkinMode::DQS) ? "DQS" : "LBS";
    rep.vertCount = ch.bodyMesh.vertCount();
    rep.triCount = ch.bodyMesh.triCount();
    rep.boneCount = static_cast<uint32_t>(ch.bones.size());
    rep.staticAudit = runStaticAudit(ch, sdfNodes);
    rep.overallPassed = rep.staticAudit.passed();

    const uint32_t nTris = ch.bodyMesh.triCount();
    std::vector<float> bindAreas(nTris, 0.0f);
    struct UEdge { uint32_t a, b; float len; };
    std::unordered_map<uint64_t, UEdge> eMap;
    eMap.reserve(nTris * 2);

    for (uint32_t t = 0; t < nTris; ++t) {
        uint32_t i0 = ch.bodyMesh.indices[3*t], i1 = ch.bodyMesh.indices[3*t+1], i2 = ch.bodyMesh.indices[3*t+2];
        const Vec3& p0 = ch.bodyMesh.positions[i0];
        const Vec3& p1 = ch.bodyMesh.positions[i1];
        const Vec3& p2 = ch.bodyMesh.positions[i2];
        bindAreas[t] = 0.5f * length(cross(p1 - p0, p2 - p0));
        uint32_t es[3][2] = {{i0,i1},{i1,i2},{i2,i0}};
        for (auto& e : es) {
            uint64_t k = edgeKey(e[0], e[1]);
            if (eMap.find(k) == eMap.end()) {
                eMap[k] = {e[0], e[1], length(ch.bodyMesh.positions[e[0]] - ch.bodyMesh.positions[e[1]])};
            }
        }
    }
    std::vector<UEdge> uniqueEdges;
    uniqueEdges.reserve(eMap.size());
    for (const auto& [k, ue] : eMap) { (void)k; uniqueEdges.push_back(ue); }

    // Precision G2 Contact Classification:
    // Derive anchor bone dynamically from ch.sockets[ch.attachSocketIdx].parentBone (no hardcoded HB_HAND_R!).
    const bool hasValidAttachSocket =
        (ch.attachSocketIdx >= 0 && ch.attachSocketIdx < static_cast<int>(ch.sockets.size()));
    const int anchorBone = hasValidAttachSocket
        ? ch.sockets[static_cast<size_t>(ch.attachSocketIdx)].parentBone
        : -1;
    const int auxAnchorBone = (anchorBone == HB_HAND_R && ch.bones.size() > static_cast<size_t>(HB_ATTACH_R))
        ? static_cast<int>(HB_ATTACH_R)
        : -1;
    std::vector<uint8_t> bodyTriIsAnchor(nTris, 0);
    if (anchorBone >= 0 && static_cast<size_t>(anchorBone) < ch.bones.size() &&
        ch.skin.weights.size() == ch.bodyMesh.vertCount() &&
        ch.skin.joints.size() == ch.bodyMesh.vertCount()) {
        for (uint32_t t = 0; t < nTris; ++t) {
            uint32_t vs[3] = {ch.bodyMesh.indices[3*t], ch.bodyMesh.indices[3*t+1], ch.bodyMesh.indices[3*t+2]};
            std::vector<int> bSum(ch.bones.size(), 0);
            for (uint32_t vi : vs) {
                for (int k = 0; k < 4; ++k) {
                    uint8_t w8 = ch.skin.weights[vi][k];
                    uint8_t bi = ch.skin.joints[vi][k];
                    if (w8 > 0 && bi < bSum.size()) bSum[bi] += w8;
                }
            }
            int anchorSum = bSum[static_cast<size_t>(anchorBone)] +
                            ((auxAnchorBone >= 0) ? bSum[static_cast<size_t>(auxAnchorBone)] : 0);
            int maxOther = 0;
            for (size_t b = 0; b < ch.bones.size(); ++b) {
                if (static_cast<int>(b) == anchorBone || static_cast<int>(b) == auxAnchorBone) continue;
                if (bSum[b] > maxOther) maxOther = bSum[b];
            }
            // Dominant anchor bone weight (>= 50% of 3*255=765 AND strictly greater than any other bone)
            if (anchorSum >= 383 && anchorSum > maxOther) {
                bodyTriIsAnchor[t] = 1;
            }
        }
    }

    const std::vector<uint32_t>& attachAllIdx = ch.socketLocalMesh.indices;
    const uint32_t nAttachTris = static_cast<uint32_t>(attachAllIdx.size() / 3);
    std::vector<uint8_t> attachTriIsGrip(nAttachTris, 0);
    if (ch.socketLocalMesh.vertCount() > 0 && ch.gripZone.valid) {
        const auto& wv = ch.socketLocalMesh.positions;
        const auto& gz = ch.gripZone;
        auto inGrip = [&](const Vec3& p) {
            float rad = detSqrt(p.x * p.x + p.z * p.z);
            return (p.y >= gz.yMin && p.y <= gz.yMax && rad <= gz.maxRadius);
        };
        for (uint32_t wt = 0; wt < nAttachTris; ++wt) {
            uint32_t a = attachAllIdx[3*wt], b = attachAllIdx[3*wt+1], c = attachAllIdx[3*wt+2];
            if (inGrip(wv[a]) && inGrip(wv[b]) && inGrip(wv[c])) {
                attachTriIsGrip[wt] = 1;
            }
        }
    }

    std::vector<Vec3> posedPos, posedNrm, attachWorld;
    TriBvh bodyBvh, attachBvh;

    for (const auto& pose : poses) {
        auto t0 = Clock::now();
        PoseQaReport pr{};
        pr.poseName = pose.name;

        EvaluatedPose ep = evaluatePose(ch, pose);
        skinMesh(ch, ep, mode, posedPos, posedNrm);

        for (const auto& ue : uniqueEdges) {
            if (ue.len < 1e-6f) continue;
            float ratio = length(posedPos[ue.a] - posedPos[ue.b]) / ue.len;
            pr.worstEdgeStretch = std::max(pr.worstEdgeStretch, ratio);
            pr.worstEdgeCompress = std::min(pr.worstEdgeCompress, ratio);
            if (ratio > thresh.maxEdgeStretch) pr.overStretchedEdges++;
            if (ratio < thresh.minEdgeCompress) pr.overCompressedEdges++;
        }

        for (uint32_t t = 0; t < nTris; ++t) {
            if (bindAreas[t] < 1e-8f) continue;
            uint32_t i0 = ch.bodyMesh.indices[3*t], i1 = ch.bodyMesh.indices[3*t+1], i2 = ch.bodyMesh.indices[3*t+2];
            float area = 0.5f * length(cross(posedPos[i1] - posedPos[i0], posedPos[i2] - posedPos[i0]));
            float ratio = area / bindAreas[t];
            pr.minAreaRatio = std::min(pr.minAreaRatio, ratio);
            pr.maxAreaRatio = std::max(pr.maxAreaRatio, ratio);
            if (ratio < thresh.minTriAreaRatio) pr.collapsedAreaTris++;
        }

        bodyBvh.build(posedPos, ch.bodyMesh.indices);
        bodyBvh.querySelf([&](uint32_t ta, uint32_t tb) {
            uint32_t a0 = ch.bodyMesh.indices[3*ta], a1 = ch.bodyMesh.indices[3*ta+1], a2 = ch.bodyMesh.indices[3*ta+2];
            uint32_t b0 = ch.bodyMesh.indices[3*tb], b1 = ch.bodyMesh.indices[3*tb+1], b2 = ch.bodyMesh.indices[3*tb+2];
            if (a0 == b0 || a0 == b1 || a0 == b2 || a1 == b0 || a1 == b1 || a1 == b2 || a2 == b0 || a2 == b1 || a2 == b2)
                return;
            Vec3 hit{};
            if (triTriIntersect(posedPos[a0], posedPos[a1], posedPos[a2],
                                posedPos[b0], posedPos[b1], posedPos[b2], hit)) {
                pr.selfIntersectionCount++;
            }
        });

        if (!attachAllIdx.empty() &&
            ch.attachSocketIdx >= 0 &&
            ch.attachSocketIdx < static_cast<int>(ep.socketWorld.size())) {
            const Transform& sw = ep.socketWorld[static_cast<size_t>(ch.attachSocketIdx)];
            attachWorld.resize(ch.socketLocalMesh.vertCount());
            for (size_t i = 0; i < attachWorld.size(); ++i) {
                attachWorld[i] = sw.applyPoint(ch.socketLocalMesh.positions[i]);
            }
            attachBvh.build(attachWorld, attachAllIdx);
            bodyBvh.queryAgainst(attachBvh, [&](uint32_t bodyTri, uint32_t attachTri) {
                uint32_t a0 = ch.bodyMesh.indices[3*bodyTri], a1 = ch.bodyMesh.indices[3*bodyTri+1], a2 = ch.bodyMesh.indices[3*bodyTri+2];
                uint32_t b0 = attachAllIdx[3*attachTri], b1 = attachAllIdx[3*attachTri+1], b2 = attachAllIdx[3*attachTri+2];
                Vec3 hit{};
                if (triTriIntersect(posedPos[a0], posedPos[a1], posedPos[a2],
                                    attachWorld[b0], attachWorld[b1], attachWorld[b2], hit)) {
                    pr.rawSocketContacts++;
                    bool isAllowedGrip = excludeGripContractFaces &&
                                         ch.gripZone.valid &&
                                         (bodyTriIsAnchor[bodyTri] != 0) &&
                                         (attachTriIsGrip[attachTri] != 0);
                    if (isAllowedGrip) {
                        pr.allowedAnchorGripContacts++;
                    } else {
                        pr.socketPenetrationCount++;
                        if (attachTriIsGrip[attachTri] == 0) pr.nonGripSocketPenetrations++;
                        else pr.gripNonAnchorPenetrations++;
                    }
                }
            });
        }

        pr.passed = (pr.selfIntersectionCount <= thresh.maxAllowedSelfHits) &&
                    (pr.socketPenetrationCount <= thresh.maxAllowedSocketHits) &&
                    (pr.overStretchedEdges == 0) &&
                    (pr.overCompressedEdges == 0) &&
                    (pr.collapsedAreaTris == 0) &&
                    (pr.maxAreaRatio <= thresh.maxTriAreaRatio);

        if (!pr.passed) rep.overallPassed = false;
        pr.cpuMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        rep.poses.push_back(std::move(pr));
    }

    rep.totalCpuMs = std::chrono::duration<double, std::milli>(Clock::now() - tAll0).count();
    return rep;
}

} // namespace ae::geo
