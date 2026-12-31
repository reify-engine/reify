// engine/modules/geo/src/gltf_anim_player.cpp — Deterministic Runtime GLB Animation Clip Sampler.
// Uses ae::core::det_sqrt & ae::core::det_floor (ZERO libm calls, 0-bit GCC 13 == Clang 18 determinism).

#include "ae/geo/gltf_anim_player.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace ae::geo {

namespace {

inline bool isFiniteF32(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

inline float canonicalizeZero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

inline Quat detNormalizeQuat(const Quat& q) noexcept {
    const float l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (!(l2 > 1e-12f)) return Quat::identity();
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {
        canonicalizeZero(q.x * inv),
        canonicalizeZero(q.y * inv),
        canonicalizeZero(q.z * inv),
        canonicalizeZero(q.w * inv)
    };
}

inline Mat4 detMat4FromTRS(const Vec3& t, const Quat& rIn, const Vec3& s) noexcept {
    const Quat r = detNormalizeQuat(rIn);
    const float xx = r.x * r.x;
    const float yy = r.y * r.y;
    const float zz = r.z * r.z;
    const float xy = r.x * r.y;
    const float xz = r.x * r.z;
    const float yz = r.y * r.z;
    const float wx = r.w * r.x;
    const float wy = r.w * r.y;
    const float wz = r.w * r.z;

    Mat4 out{};
    out.m[0]  = canonicalizeZero((1.0f - 2.0f * (yy + zz)) * s.x);
    out.m[1]  = canonicalizeZero((2.0f * (xy + wz)) * s.x);
    out.m[2]  = canonicalizeZero((2.0f * (xz - wy)) * s.x);
    out.m[3]  = 0.0f;

    out.m[4]  = canonicalizeZero((2.0f * (xy - wz)) * s.y);
    out.m[5]  = canonicalizeZero((1.0f - 2.0f * (xx + zz)) * s.y);
    out.m[6]  = canonicalizeZero((2.0f * (yz + wx)) * s.y);
    out.m[7]  = 0.0f;

    out.m[8]  = canonicalizeZero((2.0f * (xz + wy)) * s.z);
    out.m[9]  = canonicalizeZero((2.0f * (yz - wx)) * s.z);
    out.m[10] = canonicalizeZero((1.0f - 2.0f * (xx + yy)) * s.z);
    out.m[11] = 0.0f;

    out.m[12] = canonicalizeZero(t.x);
    out.m[13] = canonicalizeZero(t.y);
    out.m[14] = canonicalizeZero(t.z);
    out.m[15] = 1.0f;
    return out;
}

inline Mat4 detMat4Mul(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            const float s0 = a.m[0 * 4 + row] * b.m[col * 4 + 0];
            const float s1 = a.m[1 * 4 + row] * b.m[col * 4 + 1];
            const float s2 = a.m[2 * 4 + row] * b.m[col * 4 + 2];
            const float s3 = a.m[3 * 4 + row] * b.m[col * 4 + 3];
            out.m[col * 4 + row] = canonicalizeZero((s0 + s1) + (s2 + s3));
        }
    }
    return out;
}

[[nodiscard]] inline bool locateKeyframeInterval(const std::vector<float>& times,
                                                 float timeSec,
                                                 size_t& outI0,
                                                 size_t& outI1,
                                                 float& outAlpha,
                                                 float& outDt) noexcept {
    const size_t nK = times.size();
    outI0    = 0u;
    outI1    = 0u;
    outAlpha = 0.0f;
    outDt    = 0.0f;

    if (nK == 0u || !isFiniteF32(timeSec)) return false;
    for (size_t k = 0u; k < nK; ++k) {
        if (!isFiniteF32(times[k])) return false;
        if (k > 0u && times[k] < times[k - 1u]) return false;
    }

    if (nK <= 1u || timeSec <= times.front()) {
        outI0 = outI1 = 0u;
    } else if (timeSec >= times.back()) {
        outI0 = outI1 = nK - 1u;
    } else {
        auto it = std::upper_bound(times.begin(), times.end(), timeSec);
        if (it == times.end()) return false;
        outI1 = static_cast<size_t>(std::distance(times.begin(), it));
        if (outI1 >= nK) return false;
        outI0 = (outI1 > 0u) ? (outI1 - 1u) : 0u;
        outDt = times[outI1] - times[outI0];
        if (!isFiniteF32(outDt)) return false;
        if (outDt > 1e-8f) {
            outAlpha = (timeSec - times[outI0]) / outDt;
            if (!isFiniteF32(outAlpha)) return false;
            if (outAlpha < 0.0f) outAlpha = 0.0f;
            if (outAlpha > 1.0f) outAlpha = 1.0f;
        }
    }
    return true;
}

inline bool sampleWeightsChannelDeterministic(const ImportedAnimChannel& ch,
                                              float timeSec,
                                              std::vector<float>& ioWeights) {
    if (ch.path != AnimPath::Weights || ch.times.empty()) return false;
    const uint32_t C = ch.components;
    if (C == 0u || C > kMaxRigMorphWeights) return false;

    const size_t nK = ch.times.size();
    const size_t stride = (ch.interpolation == AnimInterpolation::CubicSpline) ? (3u * C) : C;
    if (stride == 0u || nK > (std::numeric_limits<size_t>::max() / stride) || ch.values.size() < nK * stride) return false;

    size_t i0 = 0u, i1 = 0u;
    float alpha = 0.0f, dt = 0.0f;
    if (!locateKeyframeInterval(ch.times, timeSec, i0, i1, alpha, dt)) return false;

    float staged[kMaxRigMorphWeights]{};
    if (ch.interpolation == AnimInterpolation::Step || i0 == i1) {
        const size_t valOff = (ch.interpolation == AnimInterpolation::CubicSpline) ? C : 0u;
        const size_t base   = i0 * stride + valOff;
        for (uint32_t k = 0u; k < C; ++k) {
            const float v = ch.values[base + k];
            if (!isFiniteF32(v)) return false;
            staged[k] = canonicalizeZero(v);
        }
    } else if (ch.interpolation == AnimInterpolation::Linear) {
        const float* v0 = &ch.values[i0 * C];
        const float* v1 = &ch.values[i1 * C];
        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(v1[k])) return false;
            const float outV = v0[k] + (v1[k] - v0[k]) * alpha;
            if (!isFiniteF32(outV)) return false;
            staged[k] = canonicalizeZero(outV);
        }
    } else {
        // Exact glTF 2.0 CubicSpline Hermite basis (zero FMA, explicit parenthesization)
        const float t   = alpha;
        const float t2  = t * t;
        const float t3  = t2 * t;
        const float h00 = (2.0f * t3 - 3.0f * t2) + 1.0f;
        const float h10 = ((t3 - 2.0f * t2) + t) * dt;
        const float h01 = (-2.0f * t3) + (3.0f * t2);
        const float h11 = (t3 - t2) * dt;
        if (!isFiniteF32(h00) || !isFiniteF32(h10) || !isFiniteF32(h01) || !isFiniteF32(h11)) return false;

        const float* v0 = &ch.values[i0 * stride + C];
        const float* b0 = &ch.values[i0 * stride + 2u * C];
        const float* a1 = &ch.values[i1 * stride + 0u];
        const float* v1 = &ch.values[i1 * stride + C];

        for (uint32_t k = 0u; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(b0[k]) ||
                !isFiniteF32(a1[k]) || !isFiniteF32(v1[k])) return false;
            const float p0   = h00 * v0[k] + h10 * b0[k];
            const float p1   = h01 * v1[k] + h11 * a1[k];
            const float outV = p0 + p1;
            if (!isFiniteF32(outV)) return false;
            staged[k] = canonicalizeZero(outV);
        }
    }

    if (ioWeights.size() < C) ioWeights.resize(C, 0.0f);
    for (uint32_t k = 0u; k < C; ++k) {
        ioWeights[k] = staged[k];
    }
    return true;
}

inline bool sampleChannelDeterministic(const ImportedAnimChannel& ch,
                                       float timeSec,
                                       Vec3& ioT,
                                       Quat& ioR,
                                       Vec3& ioS) noexcept {
    if (ch.times.empty() || ch.path == AnimPath::Weights) return false;
    const uint32_t C = ch.components;
    if (C == 0u || C > 4u) return false;

    const size_t nK = ch.times.size();
    const size_t stride = (ch.interpolation == AnimInterpolation::CubicSpline) ? (3u * C) : C;
    if (stride == 0u || nK > (std::numeric_limits<size_t>::max() / stride) || ch.values.size() < nK * stride) return false;

    size_t i0 = 0u, i1 = 0u;
    float alpha = 0.0f, dt = 0.0f;
    if (!locateKeyframeInterval(ch.times, timeSec, i0, i1, alpha, dt)) return false;

    float res[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    if (ch.interpolation == AnimInterpolation::Step || i0 == i1) {
        const size_t valOff = (ch.interpolation == AnimInterpolation::CubicSpline) ? C : 0u;
        const size_t base = i0 * stride + valOff;
        for (uint32_t k = 0; k < C; ++k) {
            if (!isFiniteF32(ch.values[base + k])) return false;
            res[k] = ch.values[base + k];
        }
    } else if (ch.interpolation == AnimInterpolation::Linear) {
        const float* v0 = &ch.values[i0 * C];
        const float* v1 = &ch.values[i1 * C];
        for (uint32_t k = 0; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(v1[k])) return false;
        }
        if (ch.path == AnimPath::Rotation && C == 4u) {
            const Quat q0{v0[0], v0[1], v0[2], v0[3]};
            Quat q1{v1[0], v1[1], v1[2], v1[3]};
            const float d = ((q0.x * q1.x + q0.y * q1.y) + q0.z * q1.z) + q0.w * q1.w;
            if (!isFiniteF32(d)) return false;
            if (d < 0.0f) {
                q1 = {-q1.x, -q1.y, -q1.z, -q1.w};
            }
            const float w0 = 1.0f - alpha;
            const Quat q = detNormalizeQuat({
                q0.x * w0 + q1.x * alpha,
                q0.y * w0 + q1.y * alpha,
                q0.z * w0 + q1.z * alpha,
                q0.w * w0 + q1.w * alpha
            });
            res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
        } else {
            for (uint32_t k = 0; k < C; ++k) {
                res[k] = v0[k] + (v1[k] - v0[k]) * alpha;
                if (!isFiniteF32(res[k])) return false;
            }
        }
    } else {
        // Exact glTF 2.0 CubicSpline Hermite basis (no FMA, explicit parenthesization)
        const float t   = alpha;
        const float t2  = t * t;
        const float t3  = t2 * t;
        const float h00 = (2.0f * t3 - 3.0f * t2) + 1.0f;
        const float h10 = ((t3 - 2.0f * t2) + t) * dt;
        const float h01 = (-2.0f * t3) + (3.0f * t2);
        const float h11 = (t3 - t2) * dt;
        if (!isFiniteF32(h00) || !isFiniteF32(h10) || !isFiniteF32(h01) || !isFiniteF32(h11)) return false;

        const float* v0 = &ch.values[i0 * stride + C];
        const float* b0 = &ch.values[i0 * stride + 2u * C];
        const float* a1 = &ch.values[i1 * stride + 0u];
        const float* v1 = &ch.values[i1 * stride + C];

        for (uint32_t k = 0; k < C; ++k) {
            if (!isFiniteF32(v0[k]) || !isFiniteF32(b0[k]) ||
                !isFiniteF32(a1[k]) || !isFiniteF32(v1[k])) return false;
            const float p0 = h00 * v0[k] + h10 * b0[k];
            const float p1 = h01 * v1[k] + h11 * a1[k];
            res[k] = p0 + p1;
            if (!isFiniteF32(res[k])) return false;
        }
        if (ch.path == AnimPath::Rotation && C == 4u) {
            const Quat q = detNormalizeQuat({res[0], res[1], res[2], res[3]});
            res[0] = q.x; res[1] = q.y; res[2] = q.z; res[3] = q.w;
        }
    }

    for (uint32_t k = 0; k < C; ++k) {
        if (!isFiniteF32(res[k])) return false;
    }

    if (ch.path == AnimPath::Translation && C >= 3u) {
        ioT = {canonicalizeZero(res[0]), canonicalizeZero(res[1]), canonicalizeZero(res[2])};
        return true;
    }
    if (ch.path == AnimPath::Rotation && C == 4u) {
        ioR = detNormalizeQuat({res[0], res[1], res[2], res[3]});
        return true;
    }
    if (ch.path == AnimPath::Scale && C >= 3u) {
        ioS = {canonicalizeZero(res[0]), canonicalizeZero(res[1]), canonicalizeZero(res[2])};
        return true;
    }
    return false;
}

inline GltfAnimError makeError(GltfAnimErrorCode code,
                               const char* codeStr,
                               const std::string& msg,
                               uint32_t required = 0u,
                               uint32_t limit = 0u) {
    GltfAnimError e{};
    e.code     = code;
    e.codeStr  = codeStr ? codeStr : "";
    e.message  = msg;
    e.required = required;
    e.limit    = limit;
    return e;
}

inline uint32_t meshMorphCount(const ImportedMesh& mesh) noexcept {
    size_t cnt = mesh.defaultMorphWeights.size();
    for (const auto& p : mesh.primitives) {
        cnt = std::max(cnt, p.morphTargets.size());
        cnt = std::max(cnt, p.defaultMorphWeights.size());
    }
    return static_cast<uint32_t>(cnt);
}

inline std::vector<float> extractMeshDefaultMorphWeights(const ImportedMesh& mesh) {
    const uint32_t cnt = meshMorphCount(mesh);
    std::vector<float> out(cnt, 0.0f);
    if (!mesh.defaultMorphWeights.empty()) {
        for (size_t i = 0; i < mesh.defaultMorphWeights.size() && i < out.size(); ++i) {
            out[i] = canonicalizeZero(mesh.defaultMorphWeights[i]);
        }
    } else {
        for (const auto& p : mesh.primitives) {
            if (!p.defaultMorphWeights.empty()) {
                for (size_t i = 0; i < p.defaultMorphWeights.size() && i < out.size(); ++i) {
                    out[i] = canonicalizeZero(p.defaultMorphWeights[i]);
                }
                break;
            }
        }
    }
    return out;
}

} // namespace

float GltfAnimPlayer::wrapTimeDeterministic(float timeSec, float durationSec, bool loop) noexcept {
    if (!isFiniteF32(durationSec) || !(durationSec > 0.0f) || !isFiniteF32(timeSec)) return 0.0f;
    if (!loop) {
        if (timeSec <= 0.0f) return 0.0f;
        if (timeSec >= durationSec) return durationSec;
        return canonicalizeZero(timeSec);
    }
    const float q = ae::core::det_floor(timeSec / durationSec);
    float w = timeSec - q * durationSec;
    if (w < 0.0f) w += durationSec;
    if (w >= durationSec) w = 0.0f;
    return canonicalizeZero(w);
}

bool GltfAnimPlayer::bind(const ImportedGltfAsset& asset, int skinIndex, GltfAnimError* outError) {
    bound_             = false;
    hasSkin_           = false;
    nodes_.clear();
    topoOrder_.clear();
    skin_              = ImportedSkin{};
    clips_.clear();
    rigSlotMapping_.clear();
    nodeDefaultMorphWeights_.clear();
    primaryMorphNode_  = -1;
    primaryMorphCount_ = 0u;
    lastError_         = GltfAnimError{};

    auto fail = [&](GltfAnimError err) -> bool {
        lastError_ = std::move(err);
        if (outError) *outError = lastError_;
        return false;
    };

    if (!asset.ok || asset.nodes.empty()) {
        return fail(makeError(GltfAnimErrorCode::InvalidAsset, "INVALID_ASSET",
                              "ImportedGltfAsset is not ok or contains zero nodes"));
    }
    if (skinIndex < -1) {
        return fail(makeError(GltfAnimErrorCode::InvalidSkinIndex, "INVALID_SKIN_INDEX",
                              "skinIndex < -1"));
    }
    if (skinIndex > 0 && static_cast<size_t>(skinIndex) >= asset.skins.size()) {
        return fail(makeError(GltfAnimErrorCode::InvalidSkinIndex, "INVALID_SKIN_INDEX",
                              "skinIndex out of range"));
    }

    // Fail-closed joint cap validation (> 64 skin joints -> RIG_LIMIT_EXCEEDED)
    if (skinIndex >= 0 && static_cast<size_t>(skinIndex) < asset.skins.size()) {
        const size_t jc = asset.skins[static_cast<size_t>(skinIndex)].jointNodeIndices.size();
        if (jc > kMaxRigBones) {
            return fail(makeError(
                GltfAnimErrorCode::RigLimitExceeded,
                "RIG_LIMIT_EXCEEDED",
                "Skin joint count (" + std::to_string(jc) + ") exceeds kMaxRigBones (" +
                    std::to_string(kMaxRigBones) + ")",
                static_cast<uint32_t>(jc),
                kMaxRigBones));
        }
    }

    // Fail-closed morph cap validation (> 64 morph targets/weights -> RIG_LIMIT_EXCEEDED)
    for (const auto& mesh : asset.meshes) {
        const uint32_t mc = meshMorphCount(mesh);
        if (mc > kMaxRigMorphWeights) {
            return fail(makeError(
                GltfAnimErrorCode::RigLimitExceeded,
                "RIG_LIMIT_EXCEEDED",
                "Mesh morph target count (" + std::to_string(mc) + ") exceeds kMaxRigMorphWeights (" +
                    std::to_string(kMaxRigMorphWeights) + ")",
                mc,
                kMaxRigMorphWeights));
        }
    }
    for (const auto& clip : asset.animations) {
        for (const auto& ch : clip.channels) {
            if (ch.path == AnimPath::Weights && ch.components > kMaxRigMorphWeights) {
                return fail(makeError(
                    GltfAnimErrorCode::RigLimitExceeded,
                    "RIG_LIMIT_EXCEEDED",
                    "Animation Weights channel morph count (" + std::to_string(ch.components) +
                        ") exceeds kMaxRigMorphWeights (" + std::to_string(kMaxRigMorphWeights) + ")",
                    ch.components,
                    kMaxRigMorphWeights));
            }
        }
    }

    nodes_ = asset.nodes;
    clips_ = asset.animations;

    // Build deterministic topological order (parents strictly before children)
    const size_t nNodes = nodes_.size();
    std::vector<uint8_t> visited(nNodes, 0u);
    topoOrder_.reserve(nNodes);

    auto visitDfs = [&](auto&& self, int idx) -> void {
        if (idx < 0 || static_cast<size_t>(idx) >= nNodes) return;
        if (visited[static_cast<size_t>(idx)] != 0u) return;
        visited[static_cast<size_t>(idx)] = 1u; // visiting (cycle guard)
        const int p = nodes_[static_cast<size_t>(idx)].parentIndex;
        if (p >= 0 && static_cast<size_t>(p) < nNodes && visited[static_cast<size_t>(p)] == 0u) {
            self(self, p);
        }
        visited[static_cast<size_t>(idx)] = 2u;
        topoOrder_.push_back(idx);
    };
    for (size_t i = 0; i < nNodes; ++i) {
        visitDfs(visitDfs, static_cast<int>(i));
    }

    if (skinIndex >= 0 && static_cast<size_t>(skinIndex) < asset.skins.size()) {
        skin_    = asset.skins[static_cast<size_t>(skinIndex)];
        hasSkin_ = !skin_.jointNodeIndices.empty();
    }

    // Extract per-node default morph target weights and select primary morph node deterministically
    nodeDefaultMorphWeights_.resize(nNodes);
    for (size_t i = 0; i < nNodes; ++i) {
        const int mi = nodes_[i].meshIndex;
        if (mi >= 0 && static_cast<size_t>(mi) < asset.meshes.size()) {
            nodeDefaultMorphWeights_[i] = extractMeshDefaultMorphWeights(asset.meshes[static_cast<size_t>(mi)]);
        }
    }
    // Also account for nodes targeted by Weights channels even if no static mesh default weights exist
    for (const auto& clip : clips_) {
        for (const auto& ch : clip.channels) {
            if (ch.path == AnimPath::Weights && ch.targetNode >= 0 &&
                static_cast<size_t>(ch.targetNode) < nNodes) {
                auto& dst = nodeDefaultMorphWeights_[static_cast<size_t>(ch.targetNode)];
                if (dst.size() < ch.components) dst.resize(ch.components, 0.0f);
            }
        }
    }
    // Prefer the skinned mesh node bound to `skinIndex`; otherwise first node with morph weights
    if (hasSkin_) {
        for (size_t i = 0; i < nNodes; ++i) {
            if (nodes_[i].skinIndex == skinIndex && !nodeDefaultMorphWeights_[i].empty()) {
                primaryMorphNode_  = static_cast<int>(i);
                primaryMorphCount_ = static_cast<uint32_t>(nodeDefaultMorphWeights_[i].size());
                break;
            }
        }
    }
    if (primaryMorphNode_ < 0) {
        for (size_t i = 0; i < nNodes; ++i) {
            if (!nodeDefaultMorphWeights_[i].empty()) {
                primaryMorphNode_  = static_cast<int>(i);
                primaryMorphCount_ = static_cast<uint32_t>(nodeDefaultMorphWeights_[i].size());
                break;
            }
        }
    }

    // Default 1:1 sequential mapping onto 64-bone canonical slots [0..63]
    const size_t mapCount = hasSkin_ ? skin_.jointNodeIndices.size() : nNodes;
    rigSlotMapping_.resize(mapCount, -1);
    for (size_t i = 0; i < mapCount && i < kMaxRigBones; ++i) {
        rigSlotMapping_[i] = static_cast<int>(i);
    }

    bound_ = true;
    if (outError) *outError = lastError_;
    return true;
}

void GltfAnimPlayer::setRigSlotMapping(std::vector<int> slotByJointOrNode) {
    rigSlotMapping_ = std::move(slotByJointOrNode);
}

float GltfAnimPlayer::clipDuration(int clipIndex) const noexcept {
    if (clipIndex < 0 || static_cast<size_t>(clipIndex) >= clips_.size()) return 0.0f;
    return clips_[static_cast<size_t>(clipIndex)].durationSec;
}

std::string GltfAnimPlayer::clipName(int clipIndex) const {
    if (clipIndex < 0 || static_cast<size_t>(clipIndex) >= clips_.size()) return {};
    return clips_[static_cast<size_t>(clipIndex)].name;
}

AnimSamplePose GltfAnimPlayer::sample(int clipIndex, float timeSec, bool loop) const {
    AnimSamplePose pose;
    for (uint32_t b = 0; b < kMaxRigBones; ++b) {
        pose.rigLocalMatrices[b]  = Mat4::identity();
        pose.rigGlobalMatrices[b] = Mat4::identity();
        pose.rigSkinMatrices[b]   = Mat4::identity();
    }
    pose.morphWeights.fill(0.0f);

    if (!bound_) {
        pose.error = makeError(GltfAnimErrorCode::NotBound, "NOT_BOUND",
                               "GltfAnimPlayer::sample called before successful bind()");
        return pose;
    }
    if (clipIndex < -1 || (clipIndex >= 0 && static_cast<size_t>(clipIndex) >= clips_.size())) {
        pose.error = makeError(GltfAnimErrorCode::InvalidClipIndex, "INVALID_CLIP_INDEX",
                               "clipIndex out of range");
        return pose;
    }

    const size_t nNodes = nodes_.size();
    pose.nodeLocalMatrices.resize(nNodes, Mat4::identity());
    pose.nodeGlobalMatrices.resize(nNodes, Mat4::identity());
    pose.nodeMorphWeights = nodeDefaultMorphWeights_;

    std::vector<Vec3> curT(nNodes);
    std::vector<Quat> curR(nNodes);
    std::vector<Vec3> curS(nNodes);
    std::vector<uint8_t> animated(nNodes, 0u);

    for (size_t i = 0; i < nNodes; ++i) {
        curT[i] = nodes_[i].localTranslation;
        curR[i] = detNormalizeQuat(nodes_[i].localRotation);
        curS[i] = nodes_[i].localScale;
    }

    float sampledT = 0.0f;
    if (clipIndex >= 0 && static_cast<size_t>(clipIndex) < clips_.size()) {
        const auto& clip = clips_[static_cast<size_t>(clipIndex)];
        sampledT = wrapTimeDeterministic(timeSec, clip.durationSec, loop);
        for (const auto& ch : clip.channels) {
            if (ch.targetNode < 0 || static_cast<size_t>(ch.targetNode) >= nNodes) continue;
            const size_t ni = static_cast<size_t>(ch.targetNode);
            if (ch.path == AnimPath::Weights) {
                if (ch.components > kMaxRigMorphWeights) {
                    AnimSamplePose errPose;
                    for (uint32_t b = 0; b < kMaxRigBones; ++b) {
                        errPose.rigLocalMatrices[b]  = Mat4::identity();
                        errPose.rigGlobalMatrices[b] = Mat4::identity();
                        errPose.rigSkinMatrices[b]   = Mat4::identity();
                    }
                    errPose.morphWeights.fill(0.0f);
                    errPose.error = makeError(
                        GltfAnimErrorCode::RigLimitExceeded,
                        "RIG_LIMIT_EXCEEDED",
                        "Weights channel morph count exceeds kMaxRigMorphWeights (64)",
                        ch.components,
                        kMaxRigMorphWeights);
                    return errPose;
                }
                (void)sampleWeightsChannelDeterministic(ch, sampledT, pose.nodeMorphWeights[ni]);
            } else if (sampleChannelDeterministic(ch, sampledT, curT[ni], curR[ni], curS[ni])) {
                animated[ni] = 1u;
            }
        }
    }

    // Populate primary canonical morph weight array
    if (primaryMorphNode_ >= 0 && static_cast<size_t>(primaryMorphNode_) < pose.nodeMorphWeights.size()) {
        const auto& mw = pose.nodeMorphWeights[static_cast<size_t>(primaryMorphNode_)];
        const uint32_t mc = static_cast<uint32_t>(std::min<size_t>(mw.size(), kMaxRigMorphWeights));
        pose.morphWeightCount = mc;
        for (uint32_t m = 0u; m < mc; ++m) {
            pose.morphWeights[m] = isFiniteF32(mw[m]) ? canonicalizeZero(mw[m]) : 0.0f;
        }
    }

    // Compute local matrices (animated nodes via deterministic TRS; unanimated preserve exact localMatrix)
    for (size_t i = 0; i < nNodes; ++i) {
        if (animated[i] != 0u) {
            pose.nodeLocalMatrices[i] = detMat4FromTRS(curT[i], curR[i], curS[i]);
        } else {
            Mat4 lm = nodes_[i].localMatrix;
            for (int k = 0; k < 16; ++k) lm.m[k] = canonicalizeZero(lm.m[k]);
            pose.nodeLocalMatrices[i] = lm;
        }
    }

    // Compute global matrices in guaranteed parent-before-child topological order
    for (int idx : topoOrder_) {
        const size_t i = static_cast<size_t>(idx);
        const int p = nodes_[i].parentIndex;
        if (p >= 0 && static_cast<size_t>(p) < nNodes) {
            pose.nodeGlobalMatrices[i] = detMat4Mul(pose.nodeGlobalMatrices[static_cast<size_t>(p)],
                                                    pose.nodeLocalMatrices[i]);
        } else {
            pose.nodeGlobalMatrices[i] = pose.nodeLocalMatrices[i];
        }
    }

    // Compute skinning matrices & populate 64-bone fixed slots
    uint32_t maxSlotPlusOne = 0u;
    if (hasSkin_) {
        const size_t nJ = skin_.jointNodeIndices.size();
        pose.skinMatrices.resize(nJ, Mat4::identity());
        for (size_t j = 0; j < nJ; ++j) {
            const int jNode = skin_.jointNodeIndices[j];
            if (jNode < 0 || static_cast<size_t>(jNode) >= nNodes) continue;
            const Mat4& glob = pose.nodeGlobalMatrices[static_cast<size_t>(jNode)];
            const Mat4& loc  = pose.nodeLocalMatrices[static_cast<size_t>(jNode)];
            const Mat4 ibm   = (j < skin_.inverseBindMatrices.size())
                ? skin_.inverseBindMatrices[j]
                : Mat4::identity();
            const Mat4 skinM = detMat4Mul(glob, ibm);
            pose.skinMatrices[j] = skinM;

            if (j < rigSlotMapping_.size()) {
                const int slot = rigSlotMapping_[j];
                if (slot >= 0 && static_cast<uint32_t>(slot) < kMaxRigBones) {
                    const size_t s = static_cast<size_t>(slot);
                    pose.rigLocalMatrices[s]  = loc;
                    pose.rigGlobalMatrices[s] = glob;
                    pose.rigSkinMatrices[s]   = skinM;
                    if (static_cast<uint32_t>(slot) + 1u > maxSlotPlusOne) {
                        maxSlotPlusOne = static_cast<uint32_t>(slot) + 1u;
                    }
                }
            }
        }
    } else {
        // Unskinned node-animated GLB (e.g. InterpolationTest.glb): expose nodes in 64-bone slots
        for (size_t i = 0; i < nNodes && i < rigSlotMapping_.size(); ++i) {
            const int slot = rigSlotMapping_[i];
            if (slot >= 0 && static_cast<uint32_t>(slot) < kMaxRigBones) {
                const size_t s = static_cast<size_t>(slot);
                pose.rigLocalMatrices[s]  = pose.nodeLocalMatrices[i];
                pose.rigGlobalMatrices[s] = pose.nodeGlobalMatrices[i];
                pose.rigSkinMatrices[s]   = pose.nodeGlobalMatrices[i];
                if (static_cast<uint32_t>(slot) + 1u > maxSlotPlusOne) {
                    maxSlotPlusOne = static_cast<uint32_t>(slot) + 1u;
                }
            }
        }
    }

    pose.valid           = true;
    pose.clipIndex       = clipIndex;
    pose.sampledTimeSec  = sampledT;
    pose.activeBoneCount = maxSlotPlusOne;
    pose.poseHashXxh3    = computePoseHash(pose);
    return pose;
}

uint64_t GltfAnimPlayer::computePoseHash(const AnimSamplePose& pose) noexcept {
    std::vector<uint8_t> buf;
    buf.reserve(8192u);
    ae::core::LeWriter w(buf);

    auto writeMat = [&](const Mat4& m) {
        for (int i = 0; i < 16; ++i) {
            w.write_f32(canonicalizeZero(m.m[i]));
        }
    };

    w.write_i32(pose.clipIndex);
    w.write_f32(canonicalizeZero(pose.sampledTimeSec));
    w.write_u32(pose.activeBoneCount);

    w.write_u32(static_cast<uint32_t>(pose.nodeLocalMatrices.size()));
    for (const auto& m : pose.nodeLocalMatrices) writeMat(m);

    w.write_u32(static_cast<uint32_t>(pose.nodeGlobalMatrices.size()));
    for (const auto& m : pose.nodeGlobalMatrices) writeMat(m);

    w.write_u32(static_cast<uint32_t>(pose.skinMatrices.size()));
    for (const auto& m : pose.skinMatrices) writeMat(m);

    for (uint32_t b = 0; b < kMaxRigBones; ++b) {
        writeMat(pose.rigLocalMatrices[b]);
        writeMat(pose.rigGlobalMatrices[b]);
        writeMat(pose.rigSkinMatrices[b]);
    }

    w.write_u32(pose.morphWeightCount);
    for (uint32_t m = 0u; m < pose.morphWeightCount && m < kMaxRigMorphWeights; ++m) {
        w.write_f32(canonicalizeZero(pose.morphWeights[m]));
    }

    return ae::core::xxh3_64(buf.data(), buf.size(), 0x414E494D504F5345ULL);
}

} // namespace ae::geo
