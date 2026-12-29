#include "ae/geo/rigging.hpp"
#include "ae/geo/qa_gate.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace ae::geo {

namespace {

// Distance from point p to line segment [a, b]
inline float distPointSeg(const Vec3& p, const Vec3& a, const Vec3& b, float* outT = nullptr) {
    Vec3 ab = b - a;
    float abSq = dot(ab, ab);
    float t = (abSq > 1e-10f) ? clamp01(dot(p - a, ab) / abSq) : 0.0f;
    if (outT) *outT = t;
    return length(p - (a + ab * t));
}

// Quantize float weight row across B bones into top-4 uint8 influences with exact sum == 255
void quantizeTop4(const float* row, int nBones, std::array<uint8_t, 4>& outJ, std::array<uint8_t, 4>& outW) {
    std::array<std::pair<float, int>, 32> pairs{};
    int n = std::min(nBones, 32);
    for (int b = 0; b < n; ++b) pairs[b] = {row[b], b};
    std::partial_sort(pairs.begin(), pairs.begin() + std::min(4, n), pairs.begin() + n,
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    float sum = 0.0f;
    for (int k = 0; k < 4 && k < n; ++k) sum += std::max(0.0f, pairs[k].first);

    outJ = {0, 0, 0, 0};
    outW = {0, 0, 0, 0};
    if (sum <= 1e-7f) {
        outJ[0] = 1; // hips/pelvis fallback
        outW[0] = 255;
        return;
    }

    int left = 255;
    int lastNonZero = 0;
    for (int k = 0; k < 4 && k < n; ++k) {
        outJ[k] = static_cast<uint8_t>(pairs[k].second);
        float frac = std::max(0.0f, pairs[k].first) / sum;
        int q = (k == 3) ? left : std::min(left, static_cast<int>(std::lround(frac * 255.0f)));
        outW[k] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        left -= outW[k];
        if (outW[k] > 0) lastNonZero = k;
    }
    if (left != 0) {
        int adj = static_cast<int>(outW[lastNonZero]) + left;
        outW[lastNonZero] = static_cast<uint8_t>(std::clamp(adj, 0, 255));
    }
    // Zero out joint index when weight is 0 for clean deterministic layout
    for (int k = 0; k < 4; ++k) if (outW[k] == 0) outJ[k] = 0;
}

// Build deterministic vertex adjacency list from closed triangle mesh
std::vector<std::vector<uint32_t>> buildMeshGraph(const RawMesh& mesh) {
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    std::vector<std::vector<uint32_t>> adj(nV);
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3*t], b = mesh.indices[3*t+1], c = mesh.indices[3*t+2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
    return adj;
}

void computeLocalOffsets(std::vector<RigBone>& bones) {
    for (auto& b : bones) {
        b.localOffset = (b.parent < 0) ? b.bindWorldPos : (b.bindWorldPos - bones[b.parent].bindWorldPos);
    }
}

template <int NB>
void keepTop4Float(std::array<float, NB>& row) {
    std::array<std::pair<float, int>, NB> pairs{};
    for (int b = 0; b < NB; ++b) pairs[b] = {row[b], b};
    std::partial_sort(pairs.begin(), pairs.begin() + std::min(4, NB), pairs.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    row.fill(0.0f);
    float sum = 0.0f;
    for (int k = 0; k < 4 && k < NB; ++k) {
        if (pairs[k].first > 1e-6f) {
            row[pairs[k].second] = pairs[k].first;
            sum += pairs[k].first;
        }
    }
    if (sum > 1e-7f) {
        float inv = 1.0f / sum;
        for (int k = 0; k < 4 && k < NB; ++k) row[pairs[k].second] *= inv;
    } else {
        row[1] = 1.0f;
    }
}

void projectTop4To20(
    const std::array<uint8_t, 4>& j32,
    const std::array<uint8_t, 4>& w32,
    std::array<uint8_t, 4>& outJ20,
    std::array<uint8_t, 4>& outW20) {
    float w20[20] = {0};
    for (int k = 0; k < 4; ++k) {
        uint8_t bw = w32[k];
        if (bw == 0) continue;
        float wf = bw / 255.0f;
        switch (j32[k]) {
            case HB_ROOT:
            case HB_HIPS:            w20[0] += wf; break;
            case HB_SPINE:           w20[1] += wf; break;
            case HB_SPINE1:          w20[1] += 0.5f * wf; w20[2] += 0.5f * wf; break;
            case HB_CHEST:           w20[2] += wf; break;
            case HB_NECK:            w20[3] += wf; break;
            case HB_HEAD:            w20[4] += wf; break;
            case HB_CLAVICLE_L:      w20[5] += wf; break;
            case HB_UPPER_ARM_L:     w20[6] += wf; break;
            case HB_FOREARM_L:       w20[7] += wf; break;
            case HB_HAND_L:          w20[8] += wf; break;
            case HB_CLAVICLE_R:      w20[9] += wf; break;
            case HB_UPPER_ARM_R:     w20[10] += wf; break;
            case HB_FOREARM_R:       w20[11] += wf; break;
            case HB_HAND_R:
            case HB_ATTACH_R:        w20[12] += wf; break;
            case HB_THIGH_L:         w20[13] += wf; break;
            case HB_SHIN_L:          w20[14] += wf; break;
            case HB_FOOT_L:
            case HB_TOE_L:           w20[15] += wf; break;
            case HB_THIGH_R:         w20[16] += wf; break;
            case HB_SHIN_R:          w20[17] += wf; break;
            case HB_FOOT_R:
            case HB_TOE_R:           w20[18] += wf; break;
            case HB_CAPE_ROOT:       w20[19] += wf; break;
            case HB_ATTACH_L:        w20[7] += wf; break;
            case HB_PAULDRON_L:      w20[5] += 0.45f * wf; w20[6] += 0.55f * wf; break;
            case HB_PAULDRON_R:      w20[9] += 0.45f * wf; w20[10] += 0.55f * wf; break;
            case HB_FOREARM_TWIST_L: w20[7] += 0.50f * wf; w20[8] += 0.50f * wf; break;
            case HB_FOREARM_TWIST_R: w20[11] += 0.50f * wf; w20[12] += 0.50f * wf; break;
            case HB_SKIRT_F:
            case HB_SKIRT_B:         w20[0] += wf; break;
            default:                 w20[0] += wf; break;
        }
    }
    quantizeTop4(w20, 20, outJ20, outW20);
}

// Deterministic Pose-Aware Strain-Constrained Weight Relaxation (0mm vertex displacement!)
// Evaluates the EXACT quantized Top-4 uint8 skinning (and for humanoids, ALSO the exact 20-bone
// char_qa projection!) so zero Top-4 truncation spikes can survive into QA.
template <int NB>
void relaxWeightsPoseAware(
    const RawMesh& mesh,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<std::vector<DualQuat>>& dqPosesFull,
    const std::vector<std::vector<DualQuat>>& dqPosesProj20,
    const std::vector<uint8_t>& pinned,
    const std::vector<uint32_t>& boneMask,
    std::vector<std::array<float, NB>>& W,
    int maxIters = 320) {

    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    if (nV == 0 || nF == 0 || dqPosesFull.empty()) return;

    struct UEdge { uint32_t u, v; float bindLen; };
    std::vector<UEdge> edges;
    edges.reserve(nF * 2);
    std::unordered_map<uint64_t, uint32_t> eMap;
    eMap.reserve(nF * 2);

    std::vector<float> bindAreas(nF, 0.0f);
    std::vector<std::array<uint32_t, 3>> triEdges(nF);
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = mesh.indices[3*t], i1 = mesh.indices[3*t+1], i2 = mesh.indices[3*t+2];
        bindAreas[t] = 0.5f * length(cross(mesh.positions[i1] - mesh.positions[i0],
                                           mesh.positions[i2] - mesh.positions[i0]));
        uint32_t es[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (int ei = 0; ei < 3; ++ei) {
            uint32_t lo = std::min(es[ei][0], es[ei][1]), hi = std::max(es[ei][0], es[ei][1]);
            uint64_t k = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            auto it = eMap.find(k);
            uint32_t eid;
            if (it == eMap.end()) {
                eid = static_cast<uint32_t>(edges.size());
                eMap[k] = eid;
                edges.push_back({lo, hi, length(mesh.positions[lo] - mesh.positions[hi])});
            } else {
                eid = it->second;
            }
            triEdges[t][ei] = eid;
        }
    }
    const uint32_t nE = static_cast<uint32_t>(edges.size());
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> vEdges(nV);
    for (uint32_t e = 0; e < nE; ++e) {
        vEdges[edges[e].u].push_back({edges[e].v, e});
        vEdges[edges[e].v].push_back({edges[e].u, e});
    }

    std::vector<Vec3> pos(nV);
    std::vector<std::array<uint8_t, 4>> qJ(nV), qW(nV), qJ20(nV), qW20(nV);
    std::vector<float> eCond(nE, 0.0f);
    std::vector<float> vHot(nV, 0.0f), vHot1(nV, 0.0f);
    std::vector<std::array<float, NB>> Wnext(nV);
    std::vector<std::array<float, NB>> bestW = W;
    float bestViolation = 1e9f;

    auto evalPoseSet = [&](const std::vector<std::vector<DualQuat>>& poseSet,
                           const std::vector<std::array<uint8_t, 4>>& joints,
                           const std::vector<std::array<uint8_t, 4>>& weights,
                           float& worstStr, float& worstCmp, float& minArea, float& maxArea) {
        for (const auto& dqs : poseSet) {
            for (uint32_t i = 0; i < nV; ++i) {
                DualQuat bl{{0,0,0,0}, {0,0,0,0}};
                Quat refQ = Quat::identity();
                bool hasRef = false;
                for (int k = 0; k < 4; ++k) {
                    uint8_t w8 = weights[i][k];
                    if (w8 == 0) continue;
                    float w = w8 / 255.0f;
                    const DualQuat& dq = dqs[joints[i][k]];
                    if (!hasRef) { refQ = dq.real; hasRef = true; }
                    float sgn = (dot(refQ, dq.real) < 0.0f) ? -1.0f : 1.0f;
                    bl.real = bl.real + dq.real * (w * sgn);
                    bl.dual = bl.dual + dq.dual * (w * sgn);
                }
                if (!hasRef) pos[i] = mesh.positions[i];
                else {
                    bl.normalizeInPlace();
                    pos[i] = bl.applyPoint(mesh.positions[i]);
                }
            }

            for (uint32_t e = 0; e < nE; ++e) {
                const auto& ue = edges[e];
                if (ue.bindLen < 1e-6f) continue;
                float r = length(pos[ue.u] - pos[ue.v]) / ue.bindLen;
                if (r > worstStr) worstStr = r;
                if (r < worstCmp) worstCmp = r;
                if (r > 1.48f) {
                    float exc = r - 1.48f;
                    float c = std::min(24.0f, 2.0f + 16.0f * exc + 60.0f * exc * exc);
                    if (c > eCond[e]) eCond[e] = c;
                    if (c > vHot[ue.u]) vHot[ue.u] = c;
                    if (c > vHot[ue.v]) vHot[ue.v] = c;
                } else if (r < 0.53f) {
                    float exc = 0.53f - r;
                    float c = std::min(28.0f, 2.5f + 24.0f * exc + 140.0f * exc * exc);
                    if (c > eCond[e]) eCond[e] = c;
                    if (c > vHot[ue.u]) vHot[ue.u] = c;
                    if (c > vHot[ue.v]) vHot[ue.v] = c;
                }
            }

            for (uint32_t t = 0; t < nF; ++t) {
                if (bindAreas[t] < 1e-8f) continue;
                uint32_t i0 = mesh.indices[3*t], i1 = mesh.indices[3*t+1], i2 = mesh.indices[3*t+2];
                float ar = (0.5f * length(cross(pos[i1] - pos[i0], pos[i2] - pos[i0]))) / bindAreas[t];
                if (ar < minArea) minArea = ar;
                if (ar > maxArea) maxArea = ar;
                if (ar < 0.43f || ar > 2.28f) {
                    float exc = (ar < 0.43f) ? (0.43f - ar) : (ar - 2.28f);
                    float c = (ar < 0.43f) ? std::min(28.0f, 3.0f + 26.0f * exc + 160.0f * exc * exc)
                                           : std::min(16.0f, 1.5f + 4.0f * exc);
                    for (int ei = 0; ei < 3; ++ei) {
                        uint32_t eid = triEdges[t][ei];
                        if (c > eCond[eid]) eCond[eid] = c;
                    }
                    if (c > vHot[i0]) vHot[i0] = c;
                    if (c > vHot[i1]) vHot[i1] = c;
                    if (c > vHot[i2]) vHot[i2] = c;
                }
            }
        }
    };

    for (int iter = 0; iter < maxIters; ++iter) {
        std::fill(eCond.begin(), eCond.end(), 0.0f);
        std::fill(vHot.begin(), vHot.end(), 0.0f);

        for (uint32_t i = 0; i < nV; ++i) {
            quantizeTop4(W[i].data(), NB, qJ[i], qW[i]);
            if (!dqPosesProj20.empty()) {
                projectTop4To20(qJ[i], qW[i], qJ20[i], qW20[i]);
            }
        }

        float worstStr = 1.0f, worstCmp = 1.0f, minArea = 1.0f, maxArea = 1.0f;
        evalPoseSet(dqPosesFull, qJ, qW, worstStr, worstCmp, minArea, maxArea);
        float fullStr = worstStr, fullCmp = worstCmp, fullMinA = minArea, fullMaxA = maxArea;
        if (!dqPosesProj20.empty()) {
            evalPoseSet(dqPosesProj20, qJ20, qW20, worstStr, worstCmp, minArea, maxArea);
        }

        // Strictly prioritize ZERO hard-threshold violations on the primary 32-bone rig first!
        float hardViol = std::max(0.0f, fullStr - 1.62f) * 150.0f +
                         std::max(0.0f, 0.465f - fullCmp) * 300.0f +
                         std::max(0.0f, 0.370f - fullMinA) * 300.0f +
                         std::max(0.0f, fullMaxA - 2.50f) * 25.0f;
        float softViol = std::max(0.0f, fullStr - 1.56f) * 3.0f +
                         std::max(0.0f, 0.495f - fullCmp) * 6.0f +
                         std::max(0.0f, 0.415f - fullMinA) * 6.0f +
                         std::max(0.0f, worstStr - 1.63f) * 1.5f +
                         std::max(0.0f, 0.460f - worstCmp) * 2.0f +
                         std::max(0.0f, 0.365f - minArea) * 2.0f;
        float viol = hardViol + softViol;
        if (viol < bestViolation) {
            bestViolation = viol;
            bestW = W;
        }

        // Converged on EXACT quantized Top-4 weights with generous ROM margin!
        if (fullStr <= 1.57f && fullCmp >= 0.495f && fullMinA >= 0.415f && fullMaxA <= 2.38f &&
            worstStr <= 1.62f && worstCmp >= 0.465f && minArea >= 0.375f) {
            break;
        }

        // 1-ring gentle halo feathers around strongly driven compressed/collapsed edge endpoints
        vHot1 = vHot;
        for (uint32_t i = 0; i < nV; ++i) {
            if (vHot[i] <= 0.0f) continue;
            float h1 = 0.42f * vHot[i];
            for (uint32_t nb : adj[i]) {
                if (h1 > vHot1[nb]) vHot1[nb] = h1;
            }
        }

        // Damped deterministic Jacobi update with strong directed edge conductance & Top-4 preservation
        for (uint32_t i = 0; i < nV; ++i) {
            if (pinned[i] || vHot1[i] <= 0.0f) {
                Wnext[i] = W[i];
                continue;
            }
            std::array<float, NB> acc{};
            acc.fill(0.0f);
            float wNbTot = 0.0f;
            for (const auto& [nb, eid] : vEdges[i]) {
                float c = std::max(eCond[eid], 0.22f * std::max(vHot1[i], vHot1[nb]));
                if (c <= 0.0f) continue;
                for (int b = 0; b < NB; ++b) acc[b] += c * W[nb][b];
                wNbTot += c;
            }
            if (wNbTot > 1e-6f) {
                float invNb = 1.0f / wNbTot;
                float blend = std::min(0.62f, 0.26f + 0.05f * std::min(vHot1[i], 7.0f));
                uint32_t mask = (i < boneMask.size()) ? boneMask[i] : 0xFFFFFFFFu;
                for (int b = 0; b < NB; ++b) {
                    float val = W[i][b] * (1.0f - blend) + (acc[b] * invNb) * blend;
                    Wnext[i][b] = ((mask >> b) & 1u) ? val : 0.0f;
                }
                keepTop4Float<NB>(Wnext[i]);
            } else {
                Wnext[i] = W[i];
            }
        }
        W.swap(Wnext);
    }
    W = std::move(bestW);
}

} // namespace

RiggedCharacter rigHumanoidGeodesic(
    const SdfRecipe& recipe,
    const RawMesh& bodyMesh,
    const RawMesh* attachmentMesh,
    int harmonicIters) {

    RiggedCharacter ch;
    ch.name = recipe.name;
    ch.kind = recipe.kind;
    ch.heightM = recipe.heightM;
    ch.bodyMesh = bodyMesh;

    const float H = recipe.heightM;
    const float dropRad = recipe.armDropDeg * kDeg2Rad;
    float sA = 0.0f, cA = 1.0f;
    detSinCos(dropRad, sA, cA);
    const bool isHeavy = (recipe.kind == RigKind::BipedHeavy);

    // Proportional anatomical joint positions (exact match with recipe proportions & W1E s6.2 hierarchy)
    const float yHips    = (isHeavy ? 0.495f : 0.515f) * H;
    const float ySpine   = (isHeavy ? 0.575f : 0.590f) * H;
    const float ySpine1  = (isHeavy ? 0.655f : 0.665f) * H;
    const float yChest   = (isHeavy ? 0.740f : 0.745f) * H;
    const float yNeck    = (isHeavy ? 0.835f : 0.840f) * H;
    const float yHead    = (isHeavy ? 0.895f : 0.895f) * H;

    const float xClav    = (isHeavy ? 0.068f : 0.056f) * H;
    const float xSh      = (isHeavy ? 0.172f : 0.148f) * H;
    const float ySh      = (isHeavy ? 0.794f : 0.797f) * H;
    const float lenUpper = (isHeavy ? 0.175f : 0.165f) * H;
    const float lenFore  = (isHeavy ? 0.160f : 0.155f) * H;

    Vec3 shL{ xSh, ySh, 0.0f };
    Vec3 elL = shL + Vec3{ cA * lenUpper, -sA * lenUpper, 0.0f };
    Vec3 wrL = elL + Vec3{ cA * lenFore,  -sA * lenFore,  0.0f };
    Vec3 ftL = lerp(elL, wrL, 0.52f);

    Vec3 shR{-xSh, ySh, 0.0f };
    Vec3 elR = shR + Vec3{-cA * lenUpper, -sA * lenUpper, 0.0f };
    Vec3 wrR = elR + Vec3{-cA * lenFore,  -sA * lenFore,  0.0f };
    Vec3 ftR = lerp(elR, wrR, 0.52f);

    const float xHip  = (isHeavy ? 0.077f : 0.068f) * H;
    const float yKnee = (isHeavy ? 0.275f : 0.280f) * H;
    const float yFoot = 0.048f * H;

    ch.bones.resize(HB_COUNT);
    ch.bones[HB_ROOT]        = {"root",            -1,             { 0.0f,  0.0f,    0.0f}, {}, false};
    ch.bones[HB_HIPS]        = {"hips",            HB_ROOT,        { 0.0f,  yHips,   0.0f}, {}, false};
    ch.bones[HB_SPINE]       = {"spine",           HB_HIPS,        { 0.0f,  ySpine,  0.0f}, {}, false};
    ch.bones[HB_SPINE1]      = {"spine1",          HB_SPINE,       { 0.0f,  ySpine1, 0.0f}, {}, false};
    ch.bones[HB_CHEST]       = {"chest",           HB_SPINE1,      { 0.0f,  yChest,  0.0f}, {}, false};
    ch.bones[HB_NECK]        = {"neck",            HB_CHEST,       { 0.0f,  yNeck,   0.0f}, {}, false};
    ch.bones[HB_HEAD]        = {"head",            HB_NECK,        { 0.0f,  yHead,   0.0f}, {}, false};

    ch.bones[HB_CLAVICLE_L]  = {"clavicle_L",      HB_CHEST,       { xClav, ySh,     0.0f}, {}, false};
    ch.bones[HB_UPPER_ARM_L] = {"upper_arm_L",     HB_CLAVICLE_L,  shL,                     {}, false};
    ch.bones[HB_FOREARM_L]   = {"forearm_L",       HB_UPPER_ARM_L, elL,                     {}, false};
    ch.bones[HB_HAND_L]      = {"hand_L",          HB_FOREARM_L,   wrL,                     {}, false};

    ch.bones[HB_CLAVICLE_R]  = {"clavicle_R",      HB_CHEST,       {-xClav, ySh,     0.0f}, {}, false};
    ch.bones[HB_UPPER_ARM_R] = {"upper_arm_R",     HB_CLAVICLE_R,  shR,                     {}, false};
    ch.bones[HB_FOREARM_R]   = {"forearm_R",       HB_UPPER_ARM_R, elR,                     {}, false};
    ch.bones[HB_HAND_R]      = {"hand_R",          HB_FOREARM_R,   wrR,                     {}, false};
    ch.bones[HB_ATTACH_R]    = {"attach_R",        HB_HAND_R,      wrR + Vec3{-0.015f*H, -0.01f*H, 0.018f*H}, {}, false};

    ch.bones[HB_THIGH_L]     = {"thigh_L",         HB_HIPS,        { xHip,  yHips - 0.025f*H, 0.0f}, {}, false};
    ch.bones[HB_SHIN_L]      = {"shin_L",          HB_THIGH_L,     { xHip,  yKnee,            0.0f}, {}, false};
    ch.bones[HB_FOOT_L]      = {"foot_L",          HB_SHIN_L,      { xHip,  yFoot,            0.0f}, {}, false};
    ch.bones[HB_TOE_L]       = {"toe_L",           HB_FOOT_L,      { xHip,  0.020f*H,    0.075f*H}, {}, false};

    ch.bones[HB_THIGH_R]     = {"thigh_R",         HB_HIPS,        {-xHip,  yHips - 0.025f*H, 0.0f}, {}, false};
    ch.bones[HB_SHIN_R]      = {"shin_R",          HB_THIGH_R,     {-xHip,  yKnee,            0.0f}, {}, false};
    ch.bones[HB_FOOT_R]      = {"foot_R",          HB_SHIN_R,      {-xHip,  yFoot,            0.0f}, {}, false};
    ch.bones[HB_TOE_R]       = {"toe_R",           HB_FOOT_R,      {-xHip,  0.020f*H,    0.075f*H}, {}, false};

    ch.bones[HB_CAPE_ROOT]   = {"cape_root",       HB_CHEST,       { 0.0f,  ySh, -0.095f*H}, {}, false};
    ch.bones[HB_ATTACH_L]    = {"attach_L",        HB_FOREARM_L,   lerp(elL, wrL, 0.65f),    {}, false};

    // 6 Helper Bones: pauldron_L/R (concentric with shoulder joint shL/shR for zero offset shear!), forearm_twist_L/R, skirt_F/B
    ch.bones[HB_PAULDRON_L]      = {"pauldron_L",      HB_CLAVICLE_L,  shL, {}, true};
    ch.bones[HB_PAULDRON_R]      = {"pauldron_R",      HB_CLAVICLE_R,  shR, {}, true};
    ch.bones[HB_FOREARM_TWIST_L] = {"forearm_twist_L", HB_FOREARM_L,   ftL, {}, true};
    ch.bones[HB_FOREARM_TWIST_R] = {"forearm_twist_R", HB_FOREARM_R,   ftR, {}, true};
    ch.bones[HB_SKIRT_F]         = {"skirt_F",         HB_HIPS,        { 0.0f, yHips - 0.04f*H,  0.075f*H}, {}, true};
    ch.bones[HB_SKIRT_B]         = {"skirt_B",         HB_HIPS,        { 0.0f, yHips - 0.04f*H, -0.075f*H}, {}, true};

    computeLocalOffsets(ch.bones);

    // Direct Right-Hand Grip Socket (grip_R inside right fist, 0cm air gap!)
    RigSocket gripR;
    gripR.name = "grip_R";
    gripR.parentBone = HB_HAND_R;
    Vec3 fistDir = normalize(wrR - elR);
    Vec3 palmLocal = fistDir * (0.025f * H) + recipe.attachment.socketOffset;
    gripR.localTransform.pos = palmLocal;
    gripR.localTransform.rot = Quat::fromEulerXYZDeg(
        recipe.attachment.socketEulerDeg.x,
        recipe.attachment.socketEulerDeg.y,
        recipe.attachment.socketEulerDeg.z);
    ch.sockets.push_back(gripR);
    ch.attachSocketIdx = 0;
    ch.gripExcludeRadius = 0.095f * H;

    // Derive exact cylindrical grip zone from attachment recipe geometry
    if (recipe.attachment.enabled && !recipe.attachment.nodes.empty()) {
        bool foundGrip = false;
        float flangeBottomY = 1e9f;
        for (const auto& wn : recipe.attachment.nodes) {
            if (wn.type == PrimType::Capsule && !foundGrip) {
                ch.gripZone.yMin = std::min(wn.a.y, wn.b.y) - 0.008f;
                ch.gripZone.yMax = std::max(wn.a.y, wn.b.y) - 0.004f;
                ch.gripZone.maxRadius = std::max(wn.r0, wn.r1) + 0.014f;
                foundGrip = true;
            } else if (wn.type == PrimType::BevelBox && wn.a.y > 0.05f) {
                flangeBottomY = std::min(flangeBottomY, wn.a.y - wn.b.y);
            } else if (wn.type == PrimType::LoftedRhombus) {
                flangeBottomY = std::min(flangeBottomY, wn.a.y);
            }
        }
        if (foundGrip) {
            if (flangeBottomY < 1e8f) {
                ch.gripZone.yMax = std::min(ch.gripZone.yMax, flangeBottomY - 0.001f);
            }
            ch.gripZone.valid = (ch.gripZone.yMax > ch.gripZone.yMin && ch.gripZone.maxRadius > 0.0f);
        }
    }

    if (attachmentMesh && attachmentMesh->vertCount() > 0) {
        ch.socketLocalMesh = *attachmentMesh;
    }

    // -----------------------------------------------------------------------
    // 3D Geodesic Volumetric Harmonic Binding (zero arm-torso or leg-leg bleed!)
    // -----------------------------------------------------------------------
    const uint32_t nV = bodyMesh.vertCount();
    std::vector<std::array<float, HB_COUNT>> W(nV);
    for (auto& row : W) row.fill(0.0f);

    struct BoneSeg { int bone; Vec3 a; Vec3 b; float radius; };
    std::vector<BoneSeg> segs = {
        {HB_HIPS,            {0, yHips - 0.02f*H, 0}, {0, ySpine, 0}, 0.11f*H},
        {HB_SPINE,           {0, ySpine, 0},          {0, yChest, 0}, 0.11f*H},
        {HB_CHEST,           {0, yChest, 0},          {0, yNeck, 0}, 0.125f*H},
        {HB_NECK,            {0, yNeck, 0},           {0, yHead, 0}, 0.055f*H},
        {HB_HEAD,            {0, yHead, 0},           {0, H * 0.99f, 0}, 0.095f*H},

        {HB_CLAVICLE_L,      {xClav, ySh, 0},         shL, 0.065f*H},
        {HB_UPPER_ARM_L,     shL,                     elL, 0.055f*H},
        {HB_FOREARM_L,       elL,                     ftL, 0.048f*H},
        {HB_FOREARM_TWIST_L, ftL,                     wrL, 0.045f*H},
        {HB_HAND_L,          wrL,                     wrL + normalize(wrL - elL) * (0.075f*H), 0.045f*H},

        {HB_CLAVICLE_R,      {-xClav, ySh, 0},        shR, 0.065f*H},
        {HB_UPPER_ARM_R,     shR,                     elR, 0.055f*H},
        {HB_FOREARM_R,       elR,                     ftR, 0.048f*H},
        {HB_FOREARM_TWIST_R, ftR,                     wrR, 0.045f*H},
        {HB_HAND_R,          wrR,                     wrR + normalize(wrR - elR) * (0.075f*H), 0.045f*H},

        {HB_THIGH_L,         ch.bones[HB_THIGH_L].bindWorldPos, ch.bones[HB_SHIN_L].bindWorldPos, 0.065f*H},
        {HB_SHIN_L,          ch.bones[HB_SHIN_L].bindWorldPos,  ch.bones[HB_FOOT_L].bindWorldPos, 0.052f*H},
        {HB_FOOT_L,          ch.bones[HB_FOOT_L].bindWorldPos,  ch.bones[HB_TOE_L].bindWorldPos,  0.045f*H},

        {HB_THIGH_R,         ch.bones[HB_THIGH_R].bindWorldPos, ch.bones[HB_SHIN_R].bindWorldPos, 0.065f*H},
        {HB_SHIN_R,          ch.bones[HB_SHIN_R].bindWorldPos,  ch.bones[HB_FOOT_R].bindWorldPos, 0.052f*H},
        {HB_FOOT_R,          ch.bones[HB_FOOT_R].bindWorldPos,  ch.bones[HB_TOE_R].bindWorldPos,  0.045f*H},
    };

    const float yCrotch = yHips - 0.042f * H;

    // Step 1: Smooth anatomical volumetric seed (NO hard weight cliffs at groin or pauldron!)
    for (uint32_t i = 0; i < nV; ++i) {
        const Vec3& p = bodyMesh.positions[i];
        uint8_t reg = (i < bodyMesh.regionTags.size()) ? bodyMesh.regionTags[i] : 0u;

        // Center groin bridge belongs smoothly to hips (prevents 9x sprint_stride crotch stretch!)
        if (p.y > yCrotch - 0.055f * H && p.y < yHips + 0.03f * H && std::fabs(p.x) < 0.036f * H) {
            W[i][HB_HIPS] = 1.0f;
            continue;
        }

        float bestD = 1e9f;
        int bestB = HB_HIPS;
        std::array<float, HB_COUNT> scores{};
        scores.fill(0.0f);

        for (const auto& s : segs) {
            bool isLegL = (s.bone == HB_THIGH_L || s.bone == HB_SHIN_L || s.bone == HB_FOOT_L);
            bool isLegR = (s.bone == HB_THIGH_R || s.bone == HB_SHIN_R || s.bone == HB_FOOT_R);
            // Isolate legs strictly only where left/right legs are physically separated
            if (p.y < yCrotch - 0.025f * H) {
                if (p.x >  0.008f * H && isLegR) continue;
                if (p.x < -0.008f * H && isLegL) continue;
            }
            bool isArmL = (s.bone >= HB_CLAVICLE_L && s.bone <= HB_HAND_L) || s.bone == HB_FOREARM_TWIST_L;
            bool isArmR = (s.bone >= HB_CLAVICLE_R && s.bone <= HB_HAND_R) || s.bone == HB_FOREARM_TWIST_R;
            if (p.x < -0.01f * H && isArmL) continue;
            if (p.x >  0.01f * H && isArmR) continue;
            if (p.y > yNeck + 0.02f * H && (isArmL || isArmR)) continue;

            float d = distPointSeg(p, s.a, s.b) / std::max(s.radius, 0.01f);
            if (d < bestD) { bestD = d; bestB = s.bone; }
            // Broad Gaussian kernel (1.85) yields smooth multi-ring transitions across shoulders/hips/knees!
            float w = detExp(-d * d * 1.85f);
            scores[s.bone] += w;
        }

        // Gentle helper-bone blend on pauldron cap (no sharp cliff against deltoid/clavicle)
        if (reg == 5) {
            int pb = (p.x >= 0.0f) ? HB_PAULDRON_L : HB_PAULDRON_R;
            scores[pb] += 0.65f;
        }

        float sum = 0.0f;
        for (float sc : scores) sum += sc;
        if (sum > 1e-7f) {
            for (int b = 0; b < HB_COUNT; ++b) W[i][b] = scores[b] / sum;
        } else {
            W[i][bestB] = 1.0f;
        }
    }

    // Step 2: Geodesic harmonic diffusion (honors caller harmonicIters without artificial cap)
    auto adj = buildMeshGraph(bodyMesh);
    std::vector<std::array<float, HB_COUNT>> Wnext = W;
    const int diffIters = std::max(harmonicIters, 0);

    for (int iter = 0; iter < diffIters; ++iter) {
        for (uint32_t i = 0; i < nV; ++i) {
            if (adj[i].empty()) continue;
            const Vec3& p = bodyMesh.positions[i];
            if (p.y > yHead + 0.025f * H) { Wnext[i] = W[i]; continue; }
            if (length(p - wrL) < 0.026f * H || length(p - wrR) < 0.026f * H) { Wnext[i] = W[i]; continue; }

            std::array<float, HB_COUNT> avg{};
            avg.fill(0.0f);
            float wSum = 0.0f;
            for (uint32_t nb : adj[i]) {
                float edgeLen = std::max(length(p - bodyMesh.positions[nb]), 0.002f * H);
                float ew = 1.0f / edgeLen;
                for (int b = 0; b < HB_COUNT; ++b) avg[b] += W[nb][b] * ew;
                wSum += ew;
            }
            if (wSum > 1e-7f) {
                float invW = 1.0f / wSum;
                float alpha = 0.55f;
                float sum = 0.0f;
                for (int b = 0; b < HB_COUNT; ++b) {
                    Wnext[i][b] = W[i][b] * (1.0f - alpha) + (avg[b] * invW) * alpha;
                    sum += Wnext[i][b];
                }
                if (sum > 1e-7f) for (int b = 0; b < HB_COUNT; ++b) Wnext[i][b] /= sum;
            } else {
                Wnext[i] = W[i];
            }
        }
        W.swap(Wnext);
    }

    // Step 2.5: Deterministic Pose-Aware Strain-Constrained Weight Relaxation
    // Jointly evaluates EXACT quantized Top-4 AE-RIG-26+6 AND EXACT quantized Top-4 20-bone char_qa projection!
    {
        std::vector<uint8_t> pinned(nV, 0);
        std::vector<uint32_t> boneMask(nV, 0xFFFFFFFFu);
        constexpr uint32_t kArmL = (1u<<HB_CLAVICLE_L)|(1u<<HB_UPPER_ARM_L)|(1u<<HB_FOREARM_L)|(1u<<HB_FOREARM_TWIST_L)|(1u<<HB_HAND_L)|(1u<<HB_PAULDRON_L);
        constexpr uint32_t kArmR = (1u<<HB_CLAVICLE_R)|(1u<<HB_UPPER_ARM_R)|(1u<<HB_FOREARM_R)|(1u<<HB_FOREARM_TWIST_R)|(1u<<HB_HAND_R)|(1u<<HB_PAULDRON_R);
        constexpr uint32_t kLegL = (1u<<HB_THIGH_L)|(1u<<HB_SHIN_L)|(1u<<HB_FOOT_L)|(1u<<HB_TOE_L);
        constexpr uint32_t kLegR = (1u<<HB_THIGH_R)|(1u<<HB_SHIN_R)|(1u<<HB_FOOT_R)|(1u<<HB_TOE_R);
        for (uint32_t i = 0; i < nV; ++i) {
            const Vec3& p = bodyMesh.positions[i];
            if (p.y > yHead + 0.035f * H || p.y < 0.022f * H ||
                length(p - wrL) < 0.032f * H || length(p - wrR) < 0.032f * H) {
                pinned[i] = 1;
            }
            uint32_t m = 0xFFFFFFFFu;
            m &= ~(1u << HB_SPINE1);
            // Isolate L/R arms cleanly across x=0
            if (p.x >  0.015f * H) m &= ~kArmR;
            if (p.x < -0.015f * H) m &= ~kArmL;
            // Isolate L/R legs cleanly across x=0 at ALL heights (prevents cross-crotch L/R thigh weight bleed!)
            if (p.x >  0.015f * H) m &= ~kLegR;
            if (p.x < -0.015f * H) m &= ~kLegL;
            // Keep arm bones off the lower torso/legs (never mask out hanging forearms/hands at |x| > 0.65*xSh!)
            if (p.y < ySpine && std::fabs(p.x) < xSh * 0.65f) {
                m &= ~(kArmL | kArmR | (1u<<HB_CHEST) | (1u<<HB_NECK) | (1u<<HB_HEAD));
            }
            // Keep leg bones off the upper torso/arms
            if (p.y > ySpine1) {
                m &= ~(kLegL | kLegR);
            }
            boneMask[i] = m;
        }
        // Full Anatomical Joint ROM Calibration Set (P1-06: samples full joint ROM up to 138-deg knee,
        // 160-deg shoulder, 155-deg forearm twist — strictly separate from unseen holdout test poses!)
        auto buildRomCalibrationPoses = [&]() {
            const int nb = static_cast<int>(ch.bones.size());
            auto mk = [&](const std::string& name) {
                PoseSpec p; p.name = name; p.localRotations.assign(nb, Quat::identity()); return p;
            };
            Vec3 armAxisR = normalize(ch.bones[HB_HAND_R].bindWorldPos - ch.bones[HB_FOREARM_R].bindWorldPos);
            Vec3 armAxisL = normalize(ch.bones[HB_HAND_L].bindWorldPos - ch.bones[HB_FOREARM_L].bindWorldPos);
            std::vector<PoseSpec> cal;

            // 1a. Mid-ROM symmetric knee flexion (prevents non-monotonic interior area dip around 95 deg!)
            {
                auto p = mk("rom_knee_95_sym");
                p.rootTranslation = {0.0f, -0.28f * (H / 1.80f), 0.0f};
                p.localRotations[HB_SPINE]   = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
                p.localRotations[HB_CHEST]   = Quat::fromAxisAngle({1, 0, 0}, +12.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +12.0f * kDeg2Rad) *
                                                               Quat::fromAxisAngle({1, 0, 0}, -64.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_L]  = Quat::fromAxisAngle({1, 0, 0}, +95.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -12.0f * kDeg2Rad) *
                                                               Quat::fromAxisAngle({1, 0, 0}, -64.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_R]  = Quat::fromAxisAngle({1, 0, 0}, +95.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F] = Quat::fromAxisAngle({1, 0, 0}, -42.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B] = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 1b. Max-ROM symmetric knee flexion (hip 68 deg abducted 12 deg, knee 140 deg)
            {
                auto p = mk("rom_knee_140_sym");
                p.rootTranslation = {0.0f, -0.32f * (H / 1.80f), 0.0f};
                p.localRotations[HB_SPINE]   = Quat::fromAxisAngle({1, 0, 0}, +16.0f * kDeg2Rad);
                p.localRotations[HB_CHEST]   = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +12.0f * kDeg2Rad) *
                                                               Quat::fromAxisAngle({1, 0, 0}, -68.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_L]  = Quat::fromAxisAngle({1, 0, 0}, +140.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -12.0f * kDeg2Rad) *
                                                               Quat::fromAxisAngle({1, 0, 0}, -68.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_R]  = Quat::fromAxisAngle({1, 0, 0}, +140.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F] = Quat::fromAxisAngle({1, 0, 0}, -46.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B] = Quat::fromAxisAngle({1, 0, 0}, +20.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 2a. Mid-ROM stride + opposing arm swing
            {
                auto p = mk("rom_stride_mid_L");
                p.localRotations[HB_SPINE]       = Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, -52.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +70.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, +42.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +58.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -30.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 1, 0}, +38.0f * kDeg2Rad));
                p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +30.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 1, 0}, +38.0f * kDeg2Rad));
                p.localRotations[HB_SKIRT_F]     = Quat::fromAxisAngle({1, 0, 0}, -32.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B]     = Quat::fromAxisAngle({1, 0, 0}, +30.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 2b. Max-ROM stride + opposing arm swing + torso counter-twist L
            {
                auto p = mk("rom_stride_arm_L");
                p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -20.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad));
                p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, -18.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, -58.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +134.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, +44.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +66.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -32.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 1, 0}, +40.0f * kDeg2Rad));
                p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +32.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 1, 0}, +42.0f * kDeg2Rad));
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 0, 1}, -16.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 0, 1}, +16.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F]     = Quat::fromAxisAngle({1, 0, 0}, -36.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B]     = Quat::fromAxisAngle({1, 0, 0}, +32.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 3. Max-ROM stride + opposing arm swing + torso counter-twist mirror R
            {
                auto p = mk("rom_stride_arm_R");
                p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +20.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad));
                p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R]     = Quat::fromAxisAngle({1, 0, 0}, -58.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +134.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L]     = Quat::fromAxisAngle({1, 0, 0}, +44.0f * kDeg2Rad);
                p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +66.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +48.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, -36.0f * kDeg2Rad));
                p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -38.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, +24.0f * kDeg2Rad));
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 1, 0}, +24.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 1, 0}, -19.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F]     = Quat::fromAxisAngle({1, 0, 0}, -36.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B]     = Quat::fromAxisAngle({1, 0, 0}, +32.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 4a. Pure straight-spine full-ROM 160-deg shoulder overhead raise
            {
                auto p = mk("rom_shoulder_160_straight");
                p.localRotations[HB_CLAVICLE_L]  = Quat::fromAxisAngle({0, 0, 1}, +19.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, +96.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 0, 1}, +16.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 0, 1}, +52.0f * kDeg2Rad);
                p.localRotations[HB_CLAVICLE_R]  = Quat::fromAxisAngle({0, 0, 1}, -19.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, -96.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 0, 1}, -16.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 0, 1}, -52.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 4b. Full-ROM shoulder overhead raise + spine extension/twist
            {
                auto p = mk("rom_shoulder_160_ext");
                p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -16.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, -10.0f * kDeg2Rad));
                p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, -14.0f * kDeg2Rad);
                p.localRotations[HB_CLAVICLE_L]  = Quat::fromAxisAngle({0, 0, 1}, +19.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, +98.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 0, 1}, +16.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 0, 1}, +54.0f * kDeg2Rad);
                p.localRotations[HB_CLAVICLE_R]  = Quat::fromAxisAngle({0, 0, 1}, -19.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, -98.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 0, 1}, -16.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 0, 1}, -54.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 5. Full-ROM coupled crouch + positive torso twist + cross-body arm + forearm twist
            {
                auto p = mk("rom_crouch_twist_cross_R");
                p.rootTranslation = {0.0f, -0.26f * (H / 1.80f), 0.0f};
                p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +22.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad));
                p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, +20.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +10.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, -62.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +124.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -10.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, -58.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +124.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +50.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, -32.0f * kDeg2Rad));
                p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, +28.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -36.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, +24.0f * kDeg2Rad));
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 1, 0}, +25.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 1, 0}, -18.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_TWIST_R] = Quat::fromAxisAngle(armAxisR, +70.0f * kDeg2Rad);
                p.localRotations[HB_HAND_R]          = Quat::fromAxisAngle(armAxisR, +140.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F]     = Quat::fromAxisAngle({1, 0, 0}, -40.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B]     = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 6. Exact mirror of coupled crouch + negative torso twist + cross-body arm
            {
                auto p = mk("rom_crouch_twist_cross_L");
                p.rootTranslation = {0.0f, -0.26f * (H / 1.80f), 0.0f};
                p.localRotations[HB_SPINE]       = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -22.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, +14.0f * kDeg2Rad));
                p.localRotations[HB_CHEST]       = Quat::fromAxisAngle({0, 1, 0}, -20.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_R]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, -10.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, -62.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_R]      = Quat::fromAxisAngle({1, 0, 0}, +124.0f * kDeg2Rad);
                p.localRotations[HB_THIGH_L]     = Quat::normalize(Quat::fromAxisAngle({0, 0, 1}, +10.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({1, 0, 0}, -58.0f * kDeg2Rad));
                p.localRotations[HB_SHIN_L]      = Quat::fromAxisAngle({1, 0, 0}, +124.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_L] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, -50.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, +32.0f * kDeg2Rad));
                p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 1, 0}, -28.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::normalize(Quat::fromAxisAngle({0, 1, 0}, +36.0f * kDeg2Rad) *
                                                                   Quat::fromAxisAngle({0, 0, 1}, -24.0f * kDeg2Rad));
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 1, 0}, -25.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 1, 0}, +18.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_TWIST_L] = Quat::fromAxisAngle(armAxisL, -70.0f * kDeg2Rad);
                p.localRotations[HB_HAND_L]          = Quat::fromAxisAngle(armAxisL, -140.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_F]     = Quat::fromAxisAngle({1, 0, 0}, -40.0f * kDeg2Rad);
                p.localRotations[HB_SKIRT_B]     = Quat::fromAxisAngle({1, 0, 0}, +18.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 7. Full-ROM arm drop & elbow bend
            {
                auto p = mk("rom_arm_drop");
                p.localRotations[HB_UPPER_ARM_L] = Quat::fromAxisAngle({0, 0, 1}, -38.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_L]   = Quat::fromAxisAngle({0, 1, 0}, +24.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_L]  = Quat::fromAxisAngle({0, 0, 1}, -19.0f * kDeg2Rad);
                p.localRotations[HB_UPPER_ARM_R] = Quat::fromAxisAngle({0, 0, 1}, +38.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_R]   = Quat::fromAxisAngle({0, 1, 0}, -24.0f * kDeg2Rad);
                p.localRotations[HB_PAULDRON_R]  = Quat::fromAxisAngle({0, 0, 1}, +19.0f * kDeg2Rad);
                cal.push_back(p);
            }
            // 8. Full-ROM 155-deg forearm axial twist
            {
                auto p = mk("rom_forearm_twist_155");
                p.localRotations[HB_FOREARM_TWIST_R] = Quat::fromAxisAngle(armAxisR, +77.5f * kDeg2Rad);
                p.localRotations[HB_HAND_R]          = Quat::fromAxisAngle(armAxisR, +155.0f * kDeg2Rad);
                p.localRotations[HB_FOREARM_TWIST_L] = Quat::fromAxisAngle(armAxisL, -77.5f * kDeg2Rad);
                p.localRotations[HB_HAND_L]          = Quat::fromAxisAngle(armAxisL, -155.0f * kDeg2Rad);
                cal.push_back(p);
            }
            return cal;
        };

        auto poses = buildRomCalibrationPoses();
        static constexpr int kProj[20] = {
            HB_HIPS, HB_SPINE, HB_CHEST, HB_NECK, HB_HEAD,
            HB_CLAVICLE_L, HB_UPPER_ARM_L, HB_FOREARM_L, HB_HAND_L,
            HB_CLAVICLE_R, HB_UPPER_ARM_R, HB_FOREARM_R, HB_HAND_R,
            HB_THIGH_L, HB_SHIN_L, HB_FOOT_L,
            HB_THIGH_R, HB_SHIN_R, HB_FOOT_R,
            HB_CAPE_ROOT
        };
        std::vector<std::vector<DualQuat>> dqPoses32, dqPoses20;
        dqPoses32.reserve(poses.size());
        dqPoses20.reserve(poses.size());
        for (size_t pi = 0; pi < poses.size(); ++pi) {
            EvaluatedPose ep = evaluatePose(ch, poses[pi]);
            dqPoses32.push_back(ep.skinDualQuats);
            std::vector<DualQuat> d20(20);
            for (int b = 0; b < 20; ++b) d20[b] = ep.skinDualQuats[kProj[b]];
            dqPoses20.push_back(std::move(d20));
        }
        relaxWeightsPoseAware<HB_COUNT>(bodyMesh, adj, dqPoses32, dqPoses20, pinned, boneMask, W, 900);
    }

    // Step 3: Quantize to Top-4 uint8 influences with exact sum == 255
    ch.skin.joints.resize(nV);
    ch.skin.weights.resize(nV);
    for (uint32_t i = 0; i < nV; ++i) {
        quantizeTop4(W[i].data(), HB_COUNT, ch.skin.joints[i], ch.skin.weights[i]);
    }
    return ch;
}

RiggedCharacter rigQuadrupedGeodesic(
    const SdfRecipe& recipe,
    const RawMesh& bodyMesh,
    int harmonicIters) {

    RiggedCharacter ch;
    ch.name = recipe.name;
    ch.kind = RigKind::Quadruped;
    ch.heightM = recipe.heightM;
    ch.bodyMesh = bodyMesh;

    const float H = recipe.heightM; // shoulder/withers height ~ 1.15m
    // Quadruped faces +Z, right-handed Y-up, +X left, -X right
    const float yTorso = 0.72f * H;
    const float xLeg   = 0.23f * H;
    const float zFront = 0.48f * H;
    const float zBack  = -0.46f * H;
    const float yMid   = 0.36f * H;
    const float yPaw   = 0.055f * H;

    ch.bones.resize(QB_COUNT);
    ch.bones[QB_ROOT]     = {"root",     -1,        { 0.0f,  0.0f,         0.0f}, {}, false};
    ch.bones[QB_PELVIS]   = {"pelvis",   QB_ROOT,   { 0.0f,  yTorso,       zBack}, {}, false};
    ch.bones[QB_SPINE]    = {"spine",    QB_PELVIS, { 0.0f,  yTorso + 0.02f*H, 0.0f}, {}, false};
    ch.bones[QB_CHEST]    = {"chest",    QB_SPINE,  { 0.0f,  yTorso + 0.05f*H, zFront}, {}, false};
    ch.bones[QB_NECK]     = {"neck",     QB_CHEST,  { 0.0f,  yTorso + 0.14f*H, zFront + 0.24f*H}, {}, false};
    ch.bones[QB_HEAD]     = {"head",     QB_NECK,   { 0.0f,  yTorso + 0.22f*H, zFront + 0.46f*H}, {}, false};
    ch.bones[QB_JAW]      = {"jaw",      QB_HEAD,   { 0.0f,  yTorso + 0.14f*H, zFront + 0.56f*H}, {}, false};
    ch.bones[QB_TAIL0]    = {"tail0",    QB_PELVIS, { 0.0f,  yTorso + 0.02f*H, zBack - 0.18f*H}, {}, false};
    ch.bones[QB_TAIL1]    = {"tail1",    QB_TAIL0,  { 0.0f,  yTorso - 0.06f*H, zBack - 0.46f*H}, {}, false};
    ch.bones[QB_TAIL2]    = {"tail2",    QB_TAIL1,  { 0.0f,  yTorso - 0.16f*H, zBack - 0.74f*H}, {}, false};

    // Front Left (+X, +Z)
    ch.bones[QB_FL_UPPER] = {"fl_upper", QB_CHEST,    { xLeg, yTorso - 0.04f*H, zFront}, {}, false};
    ch.bones[QB_FL_LOWER] = {"fl_lower", QB_FL_UPPER, { xLeg, yMid,             zFront - 0.04f*H}, {}, false};
    ch.bones[QB_FL_PAW]   = {"fl_paw",   QB_FL_LOWER, { xLeg, yPaw,             zFront + 0.02f*H}, {}, false};
    ch.bones[QB_FL_TOE]   = {"fl_toe",   QB_FL_PAW,   { xLeg, 0.02f*H,          zFront + 0.11f*H}, {}, false};

    // Front Right (-X, +Z)
    ch.bones[QB_FR_UPPER] = {"fr_upper", QB_CHEST,    {-xLeg, yTorso - 0.04f*H, zFront}, {}, false};
    ch.bones[QB_FR_LOWER] = {"fr_lower", QB_FR_UPPER, {-xLeg, yMid,             zFront - 0.04f*H}, {}, false};
    ch.bones[QB_FR_PAW]   = {"fr_paw",   QB_FR_LOWER, {-xLeg, yPaw,             zFront + 0.02f*H}, {}, false};
    ch.bones[QB_FR_TOE]   = {"fr_toe",   QB_FR_PAW,   {-xLeg, 0.02f*H,          zFront + 0.11f*H}, {}, false};

    // Back Left (+X, -Z)
    ch.bones[QB_BL_UPPER] = {"bl_upper", QB_PELVIS,   { xLeg, yTorso - 0.04f*H, zBack}, {}, false};
    ch.bones[QB_BL_LOWER] = {"bl_lower", QB_BL_UPPER, { xLeg, yMid,             zBack - 0.07f*H}, {}, false};
    ch.bones[QB_BL_PAW]   = {"bl_paw",   QB_BL_LOWER, { xLeg, yPaw,             zBack - 0.02f*H}, {}, false};
    ch.bones[QB_BL_TOE]   = {"bl_toe",   QB_BL_PAW,   { xLeg, 0.02f*H,          zBack + 0.08f*H}, {}, false};

    // Back Right (-X, -Z)
    ch.bones[QB_BR_UPPER] = {"br_upper", QB_PELVIS,   {-xLeg, yTorso - 0.04f*H, zBack}, {}, false};
    ch.bones[QB_BR_LOWER] = {"br_lower", QB_BR_UPPER, {-xLeg, yMid,             zBack - 0.07f*H}, {}, false};
    ch.bones[QB_BR_PAW]   = {"br_paw",   QB_BR_LOWER, {-xLeg, yPaw,             zBack - 0.02f*H}, {}, false};
    ch.bones[QB_BR_TOE]   = {"br_toe",   QB_BR_PAW,   {-xLeg, 0.02f*H,          zBack + 0.08f*H}, {}, false};

    computeLocalOffsets(ch.bones);

    struct Seg { int b; Vec3 a; Vec3 c; float r; };
    std::vector<Seg> segs = {
        {QB_PELVIS, ch.bones[QB_PELVIS].bindWorldPos, ch.bones[QB_SPINE].bindWorldPos,  0.22f*H},
        {QB_SPINE,  ch.bones[QB_SPINE].bindWorldPos,  ch.bones[QB_CHEST].bindWorldPos,  0.22f*H},
        {QB_CHEST,  ch.bones[QB_CHEST].bindWorldPos,  ch.bones[QB_NECK].bindWorldPos,   0.25f*H},
        {QB_NECK,   ch.bones[QB_NECK].bindWorldPos,   ch.bones[QB_HEAD].bindWorldPos,   0.16f*H},
        {QB_HEAD,   ch.bones[QB_HEAD].bindWorldPos,   ch.bones[QB_HEAD].bindWorldPos + Vec3{0, 0, 0.24f*H}, 0.16f*H},
        {QB_TAIL0,  ch.bones[QB_TAIL0].bindWorldPos,  ch.bones[QB_TAIL1].bindWorldPos,  0.07f*H},
        {QB_TAIL1,  ch.bones[QB_TAIL1].bindWorldPos,  ch.bones[QB_TAIL2].bindWorldPos,  0.055f*H},
        {QB_TAIL2,  ch.bones[QB_TAIL2].bindWorldPos,  ch.bones[QB_TAIL2].bindWorldPos + Vec3{0,-0.08f*H,-0.22f*H}, 0.045f*H},

        {QB_FL_UPPER, ch.bones[QB_FL_UPPER].bindWorldPos, ch.bones[QB_FL_LOWER].bindWorldPos, 0.10f*H},
        {QB_FL_LOWER, ch.bones[QB_FL_LOWER].bindWorldPos, ch.bones[QB_FL_PAW].bindWorldPos,   0.08f*H},
        {QB_FL_PAW,   ch.bones[QB_FL_PAW].bindWorldPos,   ch.bones[QB_FL_TOE].bindWorldPos,   0.07f*H},

        {QB_FR_UPPER, ch.bones[QB_FR_UPPER].bindWorldPos, ch.bones[QB_FR_LOWER].bindWorldPos, 0.10f*H},
        {QB_FR_LOWER, ch.bones[QB_FR_LOWER].bindWorldPos, ch.bones[QB_FR_PAW].bindWorldPos,   0.08f*H},
        {QB_FR_PAW,   ch.bones[QB_FR_PAW].bindWorldPos,   ch.bones[QB_FR_TOE].bindWorldPos,   0.07f*H},

        {QB_BL_UPPER, ch.bones[QB_BL_UPPER].bindWorldPos, ch.bones[QB_BL_LOWER].bindWorldPos, 0.11f*H},
        {QB_BL_LOWER, ch.bones[QB_BL_LOWER].bindWorldPos, ch.bones[QB_BL_PAW].bindWorldPos,   0.08f*H},
        {QB_BL_PAW,   ch.bones[QB_BL_PAW].bindWorldPos,   ch.bones[QB_BL_TOE].bindWorldPos,   0.07f*H},

        {QB_BR_UPPER, ch.bones[QB_BR_UPPER].bindWorldPos, ch.bones[QB_BR_LOWER].bindWorldPos, 0.11f*H},
        {QB_BR_LOWER, ch.bones[QB_BR_LOWER].bindWorldPos, ch.bones[QB_BR_PAW].bindWorldPos,   0.08f*H},
        {QB_BR_PAW,   ch.bones[QB_BR_PAW].bindWorldPos,   ch.bones[QB_BR_TOE].bindWorldPos,   0.07f*H},
    };

    const uint32_t nV = bodyMesh.vertCount();
    std::vector<std::array<float, QB_COUNT>> W(nV);
    for (auto& r : W) r.fill(0.0f);

    for (uint32_t i = 0; i < nV; ++i) {
        const Vec3& p = bodyMesh.positions[i];
        float sum = 0.0f;
        int bestB = QB_SPINE;
        float bestD = 1e9f;
        for (const auto& s : segs) {
            bool isL = (s.b >= QB_FL_UPPER && s.b <= QB_FL_TOE) || (s.b >= QB_BL_UPPER && s.b <= QB_BL_TOE);
            bool isR = (s.b >= QB_FR_UPPER && s.b <= QB_FR_TOE) || (s.b >= QB_BR_UPPER && s.b <= QB_BR_TOE);
            if (p.y < yTorso - 0.15f * H) {
                if (p.x >  0.01f * H && isR) continue;
                if (p.x < -0.01f * H && isL) continue;
            }
            float d = distPointSeg(p, s.a, s.c) / std::max(s.r, 0.01f);
            if (d < bestD) { bestD = d; bestB = s.b; }
            float w = detExp(-d * d * 2.6f);
            W[i][s.b] += w;
            sum += w;
        }
        if (sum > 1e-7f) {
            for (int b = 0; b < QB_COUNT; ++b) W[i][b] /= sum;
        } else {
            W[i][bestB] = 1.0f;
        }
    }

    auto adj = buildMeshGraph(bodyMesh);
    std::vector<std::array<float, QB_COUNT>> Wnext = W;
    const int qIters = std::max(harmonicIters, 0);
    for (int iter = 0; iter < qIters; ++iter) {
        for (uint32_t i = 0; i < nV; ++i) {
            if (adj[i].empty()) continue;
            const Vec3& p = bodyMesh.positions[i];
            std::array<float, QB_COUNT> avg{}; avg.fill(0.0f);
            float wSum = 0.0f;
            for (uint32_t nb : adj[i]) {
                float ew = 1.0f / std::max(length(p - bodyMesh.positions[nb]), 0.002f * H);
                for (int b = 0; b < QB_COUNT; ++b) avg[b] += W[nb][b] * ew;
                wSum += ew;
            }
            float invW = 1.0f / std::max(wSum, 1e-7f);
            float sum = 0.0f;
            for (int b = 0; b < QB_COUNT; ++b) {
                Wnext[i][b] = 0.45f * W[i][b] + 0.55f * (avg[b] * invW);
                sum += Wnext[i][b];
            }
            if (sum > 1e-7f) for (int b = 0; b < QB_COUNT; ++b) Wnext[i][b] /= sum;
        }
        W.swap(Wnext);
    }

    // Deterministic Pose-Aware Strain-Constrained Weight Relaxation for 4-leg rig
    {
        std::vector<uint8_t> pinned(nV, 0);
        for (uint32_t i = 0; i < nV; ++i) {
            if (bodyMesh.positions[i].y < 0.025f * H) pinned[i] = 1;
        }
        auto qPoses = buildQuadrupedStressPoses(ch);
        std::vector<std::vector<DualQuat>> dqPoses;
        for (size_t pi = 1; pi < qPoses.size(); ++pi) {
            dqPoses.push_back(evaluatePose(ch, qPoses[pi]).skinDualQuats);
        }
        relaxWeightsPoseAware<QB_COUNT>(bodyMesh, adj, dqPoses, {}, pinned, {}, W, 160);
    }

    ch.skin.joints.resize(nV);
    ch.skin.weights.resize(nV);
    for (uint32_t i = 0; i < nV; ++i) {
        quantizeTop4(W[i].data(), QB_COUNT, ch.skin.joints[i], ch.skin.weights[i]);
    }
    return ch;
}

RiggedCharacter projectToCharQa20(const RiggedCharacter& fullRig, bool excludeGripZone) {
    // Exact W1E s6.2 20-bone projection table matching unmodified char_qa B_HIPS(0)..B_CAPE(19):
    // [1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,20,21,22,24]
    static constexpr int kProj[20] = {
        HB_HIPS, HB_SPINE, HB_CHEST, HB_NECK, HB_HEAD,
        HB_CLAVICLE_L, HB_UPPER_ARM_L, HB_FOREARM_L, HB_HAND_L,
        HB_CLAVICLE_R, HB_UPPER_ARM_R, HB_FOREARM_R, HB_HAND_R,
        HB_THIGH_L, HB_SHIN_L, HB_FOOT_L,
        HB_THIGH_R, HB_SHIN_R, HB_FOOT_R,
        HB_CAPE_ROOT
    };
    static constexpr int kParent20[20] = {
        -1, 0, 1, 2, 3,
         2, 5, 6, 7,
         2, 9, 10, 11,
         0, 13, 14,
         0, 16, 17,
         2
    };

    RiggedCharacter out;
    out.name = fullRig.name;
    out.kind = fullRig.kind;
    out.heightM = fullRig.heightM;
    out.bodyMesh = fullRig.bodyMesh;
    out.gripExcludeRadius = fullRig.gripExcludeRadius;
    out.gripZone = fullRig.gripZone;

    out.bones.resize(20);
    for (int i = 0; i < 20; ++i) {
        out.bones[i] = fullRig.bones[kProj[i]];
        out.bones[i].parent = kParent20[i];
    }
    computeLocalOffsets(out.bones);

    // Remap sockets to 20-bone hand_R (index 12)
    for (const auto& s : fullRig.sockets) {
        RigSocket ns = s;
        if (s.parentBone == HB_HAND_R) ns.parentBone = 12;
        else if (s.parentBone == HB_HAND_L) ns.parentBone = 8;
        else ns.parentBone = 0;
        out.sockets.push_back(ns);
    }
    out.attachSocketIdx = fullRig.attachSocketIdx;

    // Socket attachment mesh (optionally excluding palm-grip faces within gripExcludeRadius)
    if (fullRig.socketLocalMesh.vertCount() > 0) {
        if (!excludeGripZone || fullRig.gripExcludeRadius <= 1e-5f) {
            out.socketLocalMesh = fullRig.socketLocalMesh;
        } else {
            out.socketLocalMesh.positions = fullRig.socketLocalMesh.positions;
            out.socketLocalMesh.normals = fullRig.socketLocalMesh.normals;
            out.socketLocalMesh.materialIds = fullRig.socketLocalMesh.materialIds;
            out.socketLocalMesh.regionTags = fullRig.socketLocalMesh.regionTags;
            const auto& wv = fullRig.socketLocalMesh.positions;
            const auto& wi = fullRig.socketLocalMesh.indices;
            for (size_t t = 0; t + 2 < wi.size(); t += 3) {
                uint32_t a = wi[t], b = wi[t+1], c = wi[t+2];
                if (length(wv[a]) > fullRig.gripExcludeRadius &&
                    length(wv[b]) > fullRig.gripExcludeRadius &&
                    length(wv[c]) > fullRig.gripExcludeRadius) {
                    out.socketLocalMesh.indices.push_back(a);
                    out.socketLocalMesh.indices.push_back(b);
                    out.socketLocalMesh.indices.push_back(c);
                }
            }
        }
    }

    // Project 32-bone weights onto 20-bone weights (smart helper bone splitting!)
    const uint32_t nV = fullRig.bodyMesh.vertCount();
    out.skin.joints.resize(nV);
    out.skin.weights.resize(nV);

    for (uint32_t i = 0; i < nV; ++i) {
        projectTop4To20(fullRig.skin.joints[i], fullRig.skin.weights[i],
                        out.skin.joints[i], out.skin.weights[i]);
    }
    return out;
}

} // namespace ae::geo
