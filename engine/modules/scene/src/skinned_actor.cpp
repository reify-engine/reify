#include "ae/scene/skinned_actor.hpp"

#include "ae/core/det_math.hpp"
#include "ae/geo/dual_contour.hpp"
#include "ae/geo/manifold_retopo.hpp"
#include "ae/geo/qa_gate.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace ae::scene {

namespace {

using ae::anim::DualQuat;
using ae::anim::Quat;
using ae::anim::RigPose;
using ae::anim::RigWorldPose;
using ae::anim::Vec3;

inline float clampf(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline float detAbs(float x) noexcept {
    return (x < 0.0f) ? -x : x;
}

inline float detLenSq(const Vec3& v) noexcept {
    return (v.x * v.x + v.y * v.y) + v.z * v.z;
}

inline float detLen(const Vec3& v) noexcept {
    return ae::core::det_sqrt(detLenSq(v));
}

inline Vec3 detNorm(const Vec3& v, const Vec3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
    const float l2 = detLenSq(v);
    if (l2 <= 1e-12f) return fb;
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

inline float detAcos(float x) noexcept {
    const float c = clampf(x, -1.0f, 1.0f);
    const float s = ae::core::det_sqrt((1.0f - c * c > 0.0f) ? (1.0f - c * c) : 0.0f);
    return ae::core::det_atan2(s, c);
}

inline Quat detQuatNorm(const Quat& q) noexcept {
    const float l2 = ((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w;
    if (l2 <= 1e-12f) return Quat::identity();
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

inline Quat detAxisAngle(const Vec3& axis, float rad) noexcept {
    const Vec3 a = detNorm(axis);
    float s = 0.0f, c = 1.0f;
    ae::core::det_sincos(0.5f * rad, s, c);
    return {a.x * s, a.y * s, a.z * s, c};
}

inline Quat detFromTo(const Vec3& from, const Vec3& to) noexcept {
    const Vec3 a = detNorm(from);
    const Vec3 b = detNorm(to);
    const float d = clampf(ae::anim::dot(a, b), -1.0f, 1.0f);
    if (d < -0.99999f) {
        const Vec3 orth = (detAbs(a.x) < 0.8f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
        return detAxisAngle(detNorm(ae::anim::cross(a, orth)), ae::core::kPi);
    }
    const Vec3 c = ae::anim::cross(a, b);
    return detQuatNorm({c.x, c.y, c.z, 1.0f + d});
}

inline Quat detNlerp(const Quat& a, const Quat& b, float t) noexcept {
    const float d = ((a.x * b.x + a.y * b.y) + a.z * b.z) + a.w * b.w;
    const Quat bb = (d < 0.0f) ? Quat{-b.x, -b.y, -b.z, -b.w} : b;
    return detQuatNorm({
        a.x + (bb.x - a.x) * t,
        a.y + (bb.y - a.y) * t,
        a.z + (bb.z - a.z) * t,
        a.w + (bb.w - a.w) * t
    });
}

inline Quat detExtractTwist(const Quat& q, const Vec3& unit_axis) noexcept {
    const Vec3 p = unit_axis * ae::anim::dot(Vec3{q.x, q.y, q.z}, unit_axis);
    Quat tw{p.x, p.y, p.z, q.w};
    const float l2 = ((tw.x * tw.x + tw.y * tw.y) + tw.z * tw.z) + tw.w * tw.w;
    if (l2 <= 1e-12f) return Quat::identity();
    const float inv = 1.0f / ae::core::det_sqrt(l2);
    tw = {tw.x * inv, tw.y * inv, tw.z * inv, tw.w * inv};
    if (tw.w < 0.0f) tw = -tw;
    return tw;
}

inline AeDualQuat32 packDq(const Quat& r_in, const Vec3& t) noexcept {
    const Quat r = detQuatNorm(r_in);
    const Quat tq{t.x, t.y, t.z, 0.0f};
    const Quat d = (tq * r) * 0.5f;
    AeDualQuat32 out{};
    out.real[0] = r.x; out.real[1] = r.y; out.real[2] = r.z; out.real[3] = r.w;
    out.dual[0] = d.x; out.dual[1] = d.y; out.dual[2] = d.z; out.dual[3] = d.w;
    return out;
}

inline void detDriveHelpers(const ae::anim::SkeletonRig& rig, RigPose& local_pose) noexcept {
    const int n = rig.boneCount();
    if (static_cast<int>(local_pose.local.size()) < n) return;
    for (const auto& rule : rig.helperDrivers) {
        if (rule.targetBone < 0 || rule.targetBone >= n ||
            rule.srcBoneA < 0 || rule.srcBoneA >= n) {
            continue;
        }
        const Quat& cur = local_pose.local[static_cast<size_t>(rule.targetBone)].r;
        const bool is_id = (detAbs(cur.x) < 1e-6f && detAbs(cur.y) < 1e-6f &&
                            detAbs(cur.z) < 1e-6f && detAbs(detAbs(cur.w) - 1.0f) < 1e-6f);
        if (!is_id) continue;

        if (rule.kind == ae::anim::HelperDriverKind::PauldronFollow) {
            local_pose.local[static_cast<size_t>(rule.targetBone)].r =
                detNlerp(Quat::identity(), local_pose.local[static_cast<size_t>(rule.srcBoneA)].r, rule.ratio);
        } else if (rule.kind == ae::anim::HelperDriverKind::ForearmTwistShare) {
            const Quat tw = detExtractTwist(local_pose.local[static_cast<size_t>(rule.srcBoneA)].r, rule.axis);
            local_pose.local[static_cast<size_t>(rule.targetBone)].r = detNlerp(Quat::identity(), tw, rule.ratio);
        } else if (rule.kind == ae::anim::HelperDriverKind::SkirtFlareFront &&
                   rule.srcBoneB >= 0 && rule.srcBoneB < n) {
            auto fwd_ang = [](const Quat& q) noexcept {
                const Vec3 d = q.rotate({0.0f, -1.0f, 0.0f});
                const float a = ae::core::det_atan2(d.z, -d.y);
                return (a > 0.0f) ? a : 0.0f;
            };
            const float a = fwd_ang(local_pose.local[static_cast<size_t>(rule.srcBoneA)].r);
            const float b = fwd_ang(local_pose.local[static_cast<size_t>(rule.srcBoneB)].r);
            const float m = (a > b) ? a : b;
            local_pose.local[static_cast<size_t>(rule.targetBone)].r = detAxisAngle(rule.axis, -m * rule.ratio);
        } else if (rule.kind == ae::anim::HelperDriverKind::SkirtFlareBack &&
                   rule.srcBoneB >= 0 && rule.srcBoneB < n) {
            auto back_ang = [](const Quat& q) noexcept {
                const Vec3 d = q.rotate({0.0f, -1.0f, 0.0f});
                const float a = ae::core::det_atan2(-d.z, -d.y);
                return (a > 0.0f) ? a : 0.0f;
            };
            auto fwd_ang = [](const Quat& q) noexcept {
                const Vec3 d = q.rotate({0.0f, -1.0f, 0.0f});
                const float a = ae::core::det_atan2(d.z, -d.y);
                return (a > 0.0f) ? a : 0.0f;
            };
            const float ba = back_ang(local_pose.local[static_cast<size_t>(rule.srcBoneA)].r);
            const float bb = back_ang(local_pose.local[static_cast<size_t>(rule.srcBoneB)].r);
            const float fa = fwd_ang(local_pose.local[static_cast<size_t>(rule.srcBoneA)].r);
            const float fb = fwd_ang(local_pose.local[static_cast<size_t>(rule.srcBoneB)].r);
            const float bmax = (ba > bb) ? ba : bb;
            const float fmin = (fa < fb) ? fa : fb;
            const float ang = (bmax > 0.45f * fmin) ? bmax : (0.45f * fmin);
            local_pose.local[static_cast<size_t>(rule.targetBone)].r = detAxisAngle(rule.axis, ang * rule.ratio);
        }
    }
}

void detComputeFK(const ae::anim::SkeletonRig& rig,
                  const RigPose& local_in,
                  std::vector<Vec3>& out_pos,
                  std::vector<Quat>& out_rot,
                  std::vector<AeDualQuat32>* out_dqs,
                  bool drive_helpers) noexcept {
    const size_t n = rig.bones.size();
    RigPose lp = local_in;
    if (lp.local.size() < n) {
        const size_t old = lp.local.size();
        lp.local.resize(n);
        for (size_t i = old; i < n; ++i) {
            lp.local[i] = {rig.bones[i].bindLocalPos, Quat::identity(), 1.0f};
        }
    }
    if (drive_helpers) {
        detDriveHelpers(rig, lp);
    }

    out_pos.resize(n);
    out_rot.resize(n);
    if (out_dqs) out_dqs->resize(n);

    for (size_t i = 0; i < n; ++i) {
        const int par = rig.bones[i].parent;
        if (par < 0) {
            out_pos[i] = lp.local[i].t;
            out_rot[i] = detQuatNorm(lp.local[i].r);
        } else {
            const size_t pi = static_cast<size_t>(par);
            out_rot[i] = detQuatNorm(out_rot[pi] * lp.local[i].r);
            out_pos[i] = out_pos[pi] + out_rot[pi].rotate(lp.local[i].t);
        }
        if (out_dqs) {
            const Vec3 skin_t = out_pos[i] + out_rot[i].rotate(rig.invBindPos[i]);
            (*out_dqs)[i] = packDq(out_rot[i], skin_t);
        }
    }
}

void solveDetTwoBoneRigIK(
    const ae::anim::SkeletonRig& rig,
    RigPose& local_pose,
    std::vector<Vec3>& wp_pos,
    std::vector<Quat>& wp_rot,
    int b_upper, int b_lower, int b_end, int b_toe,
    float l1, float l2,
    const Vec3& target_ankle_world,
    const Vec3& pole_hint_world,
    const Quat& target_foot_world_rot) noexcept {

    const size_t iu = static_cast<size_t>(b_upper);
    const size_t il = static_cast<size_t>(b_lower);
    const size_t ie = static_cast<size_t>(b_end);

    const Vec3 hip_pos = wp_pos[iu];
    const Vec3 to_tgt = target_ankle_world - hip_pos;
    const float dist = detLen(to_tgt);

    const float max_reach = (l1 + l2) * 0.9985f;
    const float min_reach_a = detAbs(l1 - l2) + 0.04f;
    const float min_reach_b = (l1 + l2) * 0.25f;
    const float min_reach = (min_reach_a > min_reach_b) ? min_reach_a : min_reach_b;
    const float d = clampf(dist, min_reach, max_reach);

    const Vec3 dir = (dist > 1e-6f) ? (to_tgt * (1.0f / dist)) : Vec3{0.0f, -1.0f, 0.0f};
    const float cos_alpha = clampf((l1 * l1 + d * d - l2 * l2) / (2.0f * l1 * d), -1.0f, 1.0f);
    const float alpha = detAcos(cos_alpha);

    Vec3 bend_axis = ae::anim::cross(dir, pole_hint_world);
    if (detLenSq(bend_axis) < 1e-6f) bend_axis = ae::anim::cross(dir, {1.0f, 0.0f, 0.0f});
    bend_axis = detNorm(bend_axis);
    const Vec3 pole_ortho = detNorm(ae::anim::cross(bend_axis, dir));

    float sin_a = 0.0f, cos_a = 1.0f;
    ae::core::det_sincos(alpha, sin_a, cos_a);
    const Vec3 knee_target = hip_pos + (dir * cos_a + pole_ortho * sin_a) * l1;

    // 1. Align upper leg bone toward knee_target
    const int par_u = rig.bones[iu].parent;
    const Quat par_rot = (par_u >= 0) ? wp_rot[static_cast<size_t>(par_u)] : Quat::identity();
    const Vec3 cur_u_dir = detNorm(wp_pos[il] - wp_pos[iu], {0.0f, -1.0f, 0.0f});
    const Vec3 des_u_dir = detNorm(knee_target - hip_pos, {0.0f, -1.0f, 0.0f});
    const Quat new_u_world = detQuatNorm(detFromTo(cur_u_dir, des_u_dir) * wp_rot[iu]);
    local_pose.local[iu].r = detQuatNorm(par_rot.conjugate() * new_u_world);

    wp_rot[iu] = new_u_world;
    wp_pos[il] = wp_pos[iu] + wp_rot[iu].rotate(local_pose.local[il].t);
    wp_rot[il] = detQuatNorm(wp_rot[iu] * local_pose.local[il].r);
    wp_pos[ie] = wp_pos[il] + wp_rot[il].rotate(local_pose.local[ie].t);

    // 2. Align lower leg bone toward target_ankle_world
    const Vec3 cur_l_dir = detNorm(wp_pos[ie] - wp_pos[il], {0.0f, -1.0f, 0.0f});
    const Vec3 des_l_dir = detNorm(target_ankle_world - wp_pos[il], {0.0f, -1.0f, 0.0f});
    const Quat new_l_world = detQuatNorm(detFromTo(cur_l_dir, des_l_dir) * wp_rot[il]);
    local_pose.local[il].r = detQuatNorm(wp_rot[iu].conjugate() * new_l_world);

    wp_rot[il] = new_l_world;
    wp_pos[ie] = wp_pos[il] + wp_rot[il].rotate(local_pose.local[ie].t);

    // 3. Set exact foot world rotation conformed to terrain slope & heading
    local_pose.local[ie].r = detQuatNorm(wp_rot[il].conjugate() * target_foot_world_rot);
    wp_rot[ie] = target_foot_world_rot;
    if (b_toe >= 0 && static_cast<size_t>(b_toe) < local_pose.local.size()) {
        local_pose.local[static_cast<size_t>(b_toe)].r = Quat::identity();
    }
}

inline void skinSingleVertexDqs(
    const Vec3& bp,
    const Vec3& bn,
    const std::array<uint16_t, 4>& j,
    const std::array<float, 4>& w,
    const AeDualQuat32* dqs,
    size_t n_bones,
    Vec3& out_p,
    Vec3& out_n) noexcept {

    Quat real_sum{0.0f, 0.0f, 0.0f, 0.0f};
    Quat dual_sum{0.0f, 0.0f, 0.0f, 0.0f};
    Quat ref_q = Quat::identity();
    bool has_ref = false;

    for (int k = 0; k < 4; ++k) {
        const float wk = w[static_cast<size_t>(k)];
        if (wk <= 0.0f) continue;
        const uint16_t bi = j[static_cast<size_t>(k)];
        if (bi >= n_bones) continue;
        const AeDualQuat32& dq = dqs[bi];
        const Quat rq{dq.real[0], dq.real[1], dq.real[2], dq.real[3]};
        const Quat dq_q{dq.dual[0], dq.dual[1], dq.dual[2], dq.dual[3]};
        if (!has_ref) {
            ref_q = rq;
            has_ref = true;
        }
        const float dp = ((ref_q.x * rq.x + ref_q.y * rq.y) + ref_q.z * rq.z) + ref_q.w * rq.w;
        const float sgn = (dp < 0.0f) ? -1.0f : 1.0f;
        const float sw = wk * sgn;
        real_sum = real_sum + rq * sw;
        dual_sum = dual_sum + dq_q * sw;
    }

    if (!has_ref) {
        out_p = bp;
        out_n = bn;
        return;
    }

    const float rl2 = ((real_sum.x * real_sum.x + real_sum.y * real_sum.y) +
                       real_sum.z * real_sum.z) + real_sum.w * real_sum.w;
    if (rl2 <= 1e-12f) {
        out_p = bp;
        out_n = bn;
        return;
    }
    const float inv = 1.0f / ae::core::det_sqrt(rl2);
    const Quat r = real_sum * inv;
    Quat d = dual_sum * inv;
    const float rd = ((r.x * d.x + r.y * d.y) + r.z * d.z) + r.w * d.w;
    d = {d.x - r.x * rd, d.y - r.y * rd, d.z - r.z * rd, d.w - r.w * rd};

    const Vec3 rot_p = r.rotate(bp);
    const Quat tq = (d * 2.0f) * r.conjugate();
    out_p = {rot_p.x + tq.x, rot_p.y + tq.y, rot_p.z + tq.z};
    out_n = detNorm(r.rotate(bn));
}

const uint8_t* resolveGlbBufferBytes(const fastgltf::Asset& asset, size_t bv_idx, size_t& out_len) {
    const auto& bv = asset.bufferViews[bv_idx];
    const auto& buf = asset.buffers[bv.bufferIndex];
    const uint8_t* base = nullptr;
    if (const auto* arr = std::get_if<fastgltf::sources::Array>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(arr->bytes.data());
    } else if (const auto* vec = std::get_if<fastgltf::sources::Vector>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(vec->bytes.data());
    } else if (const auto* view = std::get_if<fastgltf::sources::ByteView>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(view->bytes.data());
    }
    if (!base) {
        out_len = 0;
        return nullptr;
    }
    out_len = bv.byteLength;
    return base + bv.byteOffset;
}

const uint8_t* resolveGlbAccessorPtr(const fastgltf::Asset& asset, size_t acc_idx, size_t& out_count) {
    const auto& acc = asset.accessors[acc_idx];
    out_count = acc.count;
    if (!acc.bufferViewIndex.has_value()) return nullptr;
    size_t bv_len = 0;
    const uint8_t* p = resolveGlbBufferBytes(asset, acc.bufferViewIndex.value(), bv_len);
    return p ? (p + acc.byteOffset) : nullptr;
}

void appendLe32(std::vector<uint8_t>& dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

size_t alignBin4(std::vector<uint8_t>& bin) {
    while ((bin.size() & 3u) != 0u) bin.push_back(0u);
    return bin.size();
}

} // namespace

ae::geo::RiggedCharacter SkinnedActorInstance::buildStandardHighDetailHumanoid(
    int grid_res,
    uint32_t target_tris,
    int num_threads,
    ActorTopologySummary* out_topo) {

    using namespace ae::geo;
    SdfRecipe rec;
    rec.name = "biped_field_operator";
    rec.kind = ArchetypeKind::HumanoidStandard;
    rec.heightM = 1.80f;
    rec.gridRes = grid_res;
    rec.targetTrisLod0 = target_tris;
    rec.armDropDeg = 34.0f;
    rec.recipeSeed = 2026u;

    auto addNode = [&](SdfNode n) { rec.bodyNodes.push_back(std::move(n)); };

    // Torso lathe core
    {
        SdfNode n;
        n.type = PrimType::Lathe; n.op = CsgOp::Union;
        n.materialId = 0; n.regionTag = 2; n.a = {0.0f, 0.95f, 0.0f}; n.r0 = 0.008f;
        n.latheProfile = {{0.0f, 0.106f}, {0.10f, 0.112f}, {0.24f, 0.132f},
                          {0.38f, 0.152f}, {0.48f, 0.146f}, {0.52f, 0.086f}};
        addNode(n);
    }
    // Pelvis
    {
        SdfNode n;
        n.type = PrimType::Ellipsoid; n.op = CsgOp::SmoothUnion; n.smoothK = 0.036f;
        n.materialId = 3; n.regionTag = 2; n.a = {0.0f, 0.925f, 0.0f}; n.b = {0.118f, 0.072f, 0.080f};
        addNode(n);
    }
    // Front & back chest rig plates + collar + belt
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.022f;
        n.materialId = 0; n.regionTag = 2; n.a = {0.0f, 1.30f, 0.032f};
        n.b = {0.128f, 0.146f, 0.084f}; n.r0 = 0.024f; n.eulerDeg = {6.0f, 0.0f, 0.0f};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.010f;
        n.materialId = 1; n.regionTag = 2; n.a = {0.0f, 1.38f, 0.102f};
        n.b = {0.102f, 0.020f, 0.022f}; n.r0 = 0.006f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.014f;
        n.materialId = 0; n.regionTag = 2; n.a = {0.0f, 1.30f, -0.072f};
        n.b = {0.122f, 0.144f, 0.052f}; n.r0 = 0.020f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.014f;
        n.materialId = 2; n.regionTag = 2; n.a = {0.0f, 1.13f, 0.074f};
        n.b = {0.078f, 0.082f, 0.030f}; n.r0 = 0.014f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Torus; n.op = CsgOp::SmoothUnion; n.smoothK = 0.012f;
        n.materialId = 1; n.regionTag = 2; n.a = {0.0f, 1.045f, 0.0f};
        n.r0 = 0.114f; n.r1 = 0.019f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.010f;
        n.materialId = 1; n.regionTag = 2; n.a = {0.0f, 1.045f, 0.114f};
        n.b = {0.038f, 0.028f, 0.016f}; n.r0 = 0.006f;
        addNode(n);
    }
    // Neck & Helmeted Head + Visor
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.020f;
        n.materialId = 3; n.regionTag = 1; n.a = {0.0f, 1.45f, 0.0f}; n.b = {0.0f, 1.56f, 0.0f};
        n.r0 = 0.060f; n.r1 = 0.054f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Lathe; n.op = CsgOp::SmoothUnion; n.smoothK = 0.012f;
        n.materialId = 0; n.regionTag = 1; n.a = {0.0f, 1.54f, 0.0f}; n.r0 = 0.006f;
        n.latheProfile = {{0.0f, 0.082f}, {0.06f, 0.108f}, {0.15f, 0.114f},
                          {0.21f, 0.096f}, {0.25f, 0.048f}, {0.265f, 0.010f}};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.008f;
        n.materialId = 1; n.regionTag = 1; n.a = {0.0f, 1.71f, 0.092f};
        n.b = {0.088f, 0.018f, 0.034f}; n.r0 = 0.005f; n.eulerDeg = {14.0f, 0.0f, 0.0f};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.010f;
        n.materialId = 0; n.regionTag = 1; n.a = {0.0f, 1.62f, 0.090f};
        n.b = {0.066f, 0.048f, 0.028f}; n.r0 = 0.008f;
        addNode(n);
    }
    // Mirrored shoulders, shoulder pads, arms, forearms, gloves
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.036f; n.mirrorX = true;
        n.materialId = 3; n.regionTag = 3; n.a = {0.132f, 1.425f, 0.0f}; n.b = {0.266f, 1.435f, 0.0f};
        n.r0 = 0.055f; n.r1 = 0.050f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Ellipsoid; n.op = CsgOp::SmoothUnion; n.smoothK = 0.022f; n.mirrorX = true;
        n.materialId = 0; n.regionTag = 5; n.a = {0.282f, 1.468f, 0.0f};
        n.b = {0.082f, 0.046f, 0.076f}; n.eulerDeg = {0.0f, 0.0f, -28.0f};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.008f; n.mirrorX = true;
        n.materialId = 1; n.regionTag = 5; n.a = {0.306f, 1.490f, 0.0f};
        n.b = {0.044f, 0.012f, 0.064f}; n.r0 = 0.005f; n.eulerDeg = {0.0f, 0.0f, -28.0f};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.030f; n.mirrorX = true;
        n.materialId = 3; n.regionTag = 3; n.a = {0.266f, 1.435f, 0.0f}; n.b = {0.512f, 1.269f, 0.0f};
        n.r0 = 0.048f; n.r1 = 0.042f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.020f; n.mirrorX = true;
        n.materialId = 0; n.regionTag = 3; n.a = {0.512f, 1.269f, 0.0f}; n.b = {0.743f, 1.113f, 0.0f};
        n.r0 = 0.045f; n.r1 = 0.039f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Ellipsoid; n.op = CsgOp::SmoothUnion; n.smoothK = 0.012f; n.mirrorX = true;
        n.materialId = 3; n.regionTag = 3; n.a = {0.790f, 1.080f, 0.0f};
        n.b = {0.055f, 0.039f, 0.041f}; n.eulerDeg = {0.0f, 0.0f, -34.0f};
        addNode(n);
    }
    // Mirrored thighs, knee guards, shins, flat-soled tactical boots
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.042f; n.mirrorX = true;
        n.materialId = 3; n.regionTag = 4; n.a = {0.124f, 0.885f, 0.0f}; n.b = {0.124f, 0.504f, 0.0f};
        n.r0 = 0.064f; n.r1 = 0.052f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Ellipsoid; n.op = CsgOp::SmoothUnion; n.smoothK = 0.012f; n.mirrorX = true;
        n.materialId = 1; n.regionTag = 4; n.a = {0.126f, 0.508f, 0.042f};
        n.b = {0.042f, 0.048f, 0.030f};
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::Capsule; n.op = CsgOp::SmoothUnion; n.smoothK = 0.022f; n.mirrorX = true;
        n.materialId = 0; n.regionTag = 4; n.a = {0.124f, 0.504f, 0.0f}; n.b = {0.124f, 0.086f, 0.0f};
        n.r0 = 0.054f; n.r1 = 0.043f;
        addNode(n);
    }
    {
        SdfNode n;
        n.type = PrimType::BevelBox; n.op = CsgOp::SmoothUnion; n.smoothK = 0.014f; n.mirrorX = true;
        n.materialId = 3; n.regionTag = 4; n.a = {0.124f, 0.046f, 0.048f};
        n.b = {0.048f, 0.044f, 0.105f}; n.r0 = 0.016f;
        addNode(n);
    }

    rec.finalize();

    const AABB bounds = rec.computeWorldBounds(rec.bodyNodes, 0.05f);
    DualContourConfig dc_cfg;
    dc_cfg.gridRes = rec.gridRes;
    dc_cfg.numThreads = (num_threads > 0) ? num_threads : 1;
    dc_cfg.keepLargestComponentOnly = true;
    RawMesh raw = extractDualContourQEF(rec.bodyNodes, bounds, dc_cfg, nullptr);

    RetopoConfig rc;
    rc.targetTris = target_tris;
    rc.taubinIters = 1;
    rc.minTriQuality = 0.14f;
    rc.checkLocalSelfIntersect = true;
    rc.optimizeMeshopt = true;
    RetopoStats stats{};
    RawMesh lod0 = manifoldRetopo(raw, rc, nullptr, &stats, &rec.bodyNodes);

    RiggedCharacter rig = rigHumanoidGeodesic(rec, lod0, nullptr, 64);

    if (out_topo) {
        out_topo->vertex_count = lod0.vertCount();
        out_topo->triangle_count = lod0.triCount();
        out_topo->active_bone_count = static_cast<uint32_t>(rig.bones.size());
        out_topo->non_manifold_edges = stats.nonManifoldEdges;
        out_topo->open_edges = stats.openEdges;
        out_topo->degenerate_tris = stats.degenerateTris;
        out_topo->inverted_normal_tris = stats.invertedNormalTris;
        out_topo->watertight = (stats.nonManifoldEdges == 0 && stats.openEdges == 0 &&
                                stats.degenerateTris == 0 && stats.invertedNormalTris == 0);
    }
    return rig;
}

ae::geo::RiggedCharacter SkinnedActorInstance::buildLowDetailFaultMannequin() {
    using namespace ae::geo;
    RiggedCharacter rig;
    rig.name = "low_detail_box_mannequin";
    rig.kind = ArchetypeKind::HumanoidStandard;
    rig.heightM = 1.75f;

    // Build an intentional 400-triangle coarse subdivided box mannequin (10x10x10 grid = 1200? No: 4x4x4 = 192,
    // use 6x6x5 = 312? Let's build 10 stacked boxes = 10 * 12 = 120, or subdivided box -> exact 400 tris!)
    // A closed UV-sphere/cylinder grid with 20 rings x 10 segments = 20 * 10 * 2 = 400 triangles!
    const int n_seg = 10;
    const int n_rings = 21; // 19 inner rings + 2 poles -> (18*10*2 + 2*10) = 380? Use 20 inner + 2 poles = 19*20 + 20 = 400 tris!
    // Exact: 20 vertical bands between 2 poles: top cap 10 tris + 19 middle quads (19*10*2=380) + bottom cap 10 tris = 400 tris!
    RawMesh& m = rig.bodyMesh;
    m.positions.push_back({0.0f, 0.0f, 0.0f}); // bottom pole (idx 0)
    for (int r = 1; r <= n_rings - 1; ++r) {
        const float y = (static_cast<float>(r) / static_cast<float>(n_rings)) * 1.75f;
        const float rad = (y > 1.45f) ? 0.14f : ((y > 0.85f) ? 0.24f : 0.18f);
        for (int s = 0; s < n_seg; ++s) {
            const float ang = (2.0f * ae::core::kPi * static_cast<float>(s)) / static_cast<float>(n_seg);
            float sn = 0.0f, cs = 1.0f;
            ae::core::det_sincos(ang, sn, cs);
            m.positions.push_back({rad * cs, y, rad * sn});
        }
    }
    const uint32_t top_pole = static_cast<uint32_t>(m.positions.size());
    m.positions.push_back({0.0f, 1.75f, 0.0f});

    // Bottom cap (10 tris)
    for (int s = 0; s < n_seg; ++s) {
        const uint32_t a = 1u + static_cast<uint32_t>(s);
        const uint32_t b = 1u + static_cast<uint32_t>((s + 1) % n_seg);
        m.indices.push_back(0u); m.indices.push_back(a); m.indices.push_back(b);
    }
    // 19 middle bands (19 * 10 * 2 = 380 tris)
    for (int r = 0; r < n_rings - 2; ++r) {
        const uint32_t base0 = 1u + static_cast<uint32_t>(r * n_seg);
        const uint32_t base1 = base0 + static_cast<uint32_t>(n_seg);
        for (int s = 0; s < n_seg; ++s) {
            const uint32_t sn = static_cast<uint32_t>((s + 1) % n_seg);
            m.indices.push_back(base0 + static_cast<uint32_t>(s));
            m.indices.push_back(base1 + static_cast<uint32_t>(s));
            m.indices.push_back(base1 + sn);
            m.indices.push_back(base0 + static_cast<uint32_t>(s));
            m.indices.push_back(base1 + sn);
            m.indices.push_back(base0 + sn);
        }
    }
    // Top cap (10 tris) -> Total = 10 + 380 + 10 = 400 tris!
    const uint32_t last_ring = 1u + static_cast<uint32_t>((n_rings - 2) * n_seg);
    for (int s = 0; s < n_seg; ++s) {
        const uint32_t a = last_ring + static_cast<uint32_t>(s);
        const uint32_t b = last_ring + static_cast<uint32_t>((s + 1) % n_seg);
        m.indices.push_back(a); m.indices.push_back(top_pole); m.indices.push_back(b);
    }
    m.materialIds.assign(m.positions.size(), 0);
    m.regionTags.assign(m.positions.size(), 0);
    recomputeSmoothNormals(m);

    // Only 4 bones (deliberately violates >= 16 bones AND >= 5000 tris!)
    rig.bones = {
        {"root",  -1, {0.0f, 0.00f, 0.0f}, {0.0f, 0.00f, 0.0f}, false},
        {"hips",   0, {0.0f, 0.90f, 0.0f}, {0.0f, 0.90f, 0.0f}, false},
        {"chest",  1, {0.0f, 1.35f, 0.0f}, {0.0f, 0.45f, 0.0f}, false},
        {"head",   2, {0.0f, 1.65f, 0.0f}, {0.0f, 0.30f, 0.0f}, false}
    };
    rig.skin.joints.resize(m.positions.size(), {1, 0, 0, 0});
    rig.skin.weights.resize(m.positions.size(), {255, 0, 0, 0});
    for (size_t i = 0; i < m.positions.size(); ++i) {
        const float y = m.positions[i].y;
        uint8_t b = (y > 1.50f) ? 3u : ((y > 1.10f) ? 2u : ((y > 0.30f) ? 1u : 0u));
        rig.skin.joints[i] = {b, 0, 0, 0};
        rig.skin.weights[i] = {255, 0, 0, 0};
    }
    return rig;
}

bool SkinnedActorInstance::createFromRiggedCharacter(
    uint32_t actor_id,
    const ae::geo::RiggedCharacter& rig_char,
    SkinnedActorInstance& out_actor,
    std::string& out_error,
    const ActorValidationPolicy& policy) {

    out_error.clear();
    const uint32_t v_count = rig_char.bodyMesh.vertCount();
    const uint32_t t_count = rig_char.bodyMesh.triCount();
    const uint32_t b_count = static_cast<uint32_t>(rig_char.bones.size());

    if (v_count == 0 || t_count == 0 || b_count == 0) {
        out_error = "SkinnedActorInstance requires non-empty skinned mesh and skeleton";
        return false;
    }
    if (rig_char.skin.joints.size() != v_count || rig_char.skin.weights.size() != v_count) {
        out_error = "SkinnedActorInstance skin joint/weight array size mismatch";
        return false;
    }

    const ae::geo::StaticTopoAudit topo_aud = ae::geo::auditStaticTopology(rig_char.bodyMesh, nullptr, false);
    const bool is_watertight = (topo_aud.nonManifoldEdges == 0 &&
                                topo_aud.openEdges == 0 &&
                                topo_aud.degenerateTris == 0 &&
                                topo_aud.invertedNormalTris == 0);

    if (!policy.allow_fault_injection) {
        if (t_count < policy.min_triangles) {
            out_error = "SkinnedActorInstance rejected low-detail mesh: tris=" + std::to_string(t_count) +
                        " < " + std::to_string(policy.min_triangles);
            return false;
        }
        if (b_count < policy.min_active_bones) {
            out_error = "SkinnedActorInstance rejected under-rigged skeleton: bones=" + std::to_string(b_count) +
                        " < " + std::to_string(policy.min_active_bones);
            return false;
        }
        if (policy.require_watertight && !is_watertight) {
            out_error = "SkinnedActorInstance rejected non-watertight mesh (nm=" +
                        std::to_string(topo_aud.nonManifoldEdges) + ", open=" +
                        std::to_string(topo_aud.openEdges) + ", deg=" +
                        std::to_string(topo_aud.degenerateTris) + ", invN=" +
                        std::to_string(topo_aud.invertedNormalTris) + ")";
            return false;
        }
    }

    SkinnedActorInstance inst;
    inst.actor_id_ = actor_id;
    inst.source_flags_ = AE_ACTOR_FLAG_GEO_SOURCE | AE_ACTOR_FLAG_DQS_SKINNED |
                         (is_watertight ? AE_ACTOR_FLAG_WATERTIGHT : 0u);
    inst.topo_.vertex_count = v_count;
    inst.topo_.triangle_count = t_count;
    inst.topo_.active_bone_count = b_count;
    inst.topo_.non_manifold_edges = topo_aud.nonManifoldEdges;
    inst.topo_.open_edges = topo_aud.openEdges;
    inst.topo_.degenerate_tris = topo_aud.degenerateTris;
    inst.topo_.inverted_normal_tris = topo_aud.invertedNormalTris;
    inst.topo_.watertight = is_watertight;

    std::vector<std::string> names(b_count);
    std::vector<int> parents(b_count, -1);
    std::vector<Vec3> locals(b_count);
    std::vector<Vec3> inv_bind(b_count);
    for (size_t i = 0; i < b_count; ++i) {
        names[i] = rig_char.bones[i].name;
        parents[i] = rig_char.bones[i].parent;
        locals[i] = {rig_char.bones[i].localOffset.x,
                     rig_char.bones[i].localOffset.y,
                     rig_char.bones[i].localOffset.z};
        inv_bind[i] = {-rig_char.bones[i].bindWorldPos.x,
                       -rig_char.bones[i].bindWorldPos.y,
                       -rig_char.bones[i].bindWorldPos.z};
    }
    inst.rig_ = ae::anim::SkeletonRig::fromBindHierarchy(names, parents, locals, inv_bind, true);

    inst.bind_pos_.resize(v_count);
    inst.bind_nrm_.resize(v_count);
    inst.bind_uv_.resize(v_count);
    inst.bind_mat_.resize(v_count);
    inst.joints_.resize(v_count);
    inst.weights_.resize(v_count);

    for (size_t i = 0; i < v_count; ++i) {
        const auto& p = rig_char.bodyMesh.positions[i];
        inst.bind_pos_[i] = {p.x, p.y, p.z};
        if (i < rig_char.bodyMesh.normals.size()) {
            const auto& n = rig_char.bodyMesh.normals[i];
            inst.bind_nrm_[i] = detNorm({n.x, n.y, n.z});
        } else {
            inst.bind_nrm_[i] = {0.0f, 1.0f, 0.0f};
        }
        // Cylindrical deterministic UV projection when un-unwrapped RawMesh is supplied
        const float u = 0.5f + ae::core::det_atan2(p.z, p.x) / (2.0f * ae::core::kPi);
        const float v = clampf(p.y / (rig_char.heightM > 0.1f ? rig_char.heightM : 1.8f), 0.0f, 1.0f);
        inst.bind_uv_[i] = {u, v};
        const uint32_t raw_mat = (i < rig_char.bodyMesh.materialIds.size())
                                     ? static_cast<uint32_t>(rig_char.bodyMesh.materialIds[i])
                                     : 0u;
        inst.bind_mat_[i] = (raw_mat == AE_MATERIAL_ID_INVALID)
                                ? AE_MATERIAL_ID_DEFAULT_ACTOR
                                : raw_mat;
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            inst.joints_[i][static_cast<size_t>(k)] = rig_char.skin.joints[i][static_cast<size_t>(k)];
            const float wf = static_cast<float>(rig_char.skin.weights[i][static_cast<size_t>(k)]) / 255.0f;
            inst.weights_[i][static_cast<size_t>(k)] = wf;
            wsum += wf;
        }
        if (wsum > 1e-6f) {
            const float inv = 1.0f / wsum;
            for (int k = 0; k < 4; ++k) inst.weights_[i][static_cast<size_t>(k)] *= inv;
        } else {
            inst.joints_[i] = {0, 0, 0, 0};
            inst.weights_[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }
    inst.indices_ = rig_char.bodyMesh.indices;
    inst.skinned_verts_.resize(v_count);
    inst.bone_dqs_.resize(b_count);

    inst.indexFootSoleVertices();
    out_actor = std::move(inst);
    return true;
}

bool SkinnedActorInstance::createFromGlb(
    uint32_t actor_id,
    const std::string& glb_path,
    SkinnedActorInstance& out_actor,
    std::string& out_error,
    const ActorValidationPolicy& policy) {

    out_error.clear();
    fastgltf::Parser parser;
    auto data = fastgltf::GltfDataBuffer::FromPath(glb_path);
    if (data.error() != fastgltf::Error::None) {
        out_error = "fastgltf cannot open GLB: " + glb_path;
        return false;
    }
    auto asset_exp = parser.loadGltfBinary(
        data.get(), std::filesystem::path(glb_path).parent_path(), fastgltf::Options::None);
    if (asset_exp.error() != fastgltf::Error::None) {
        out_error = "fastgltf failed to parse GLB: " + glb_path;
        return false;
    }
    const auto& asset = asset_exp.get();
    if (asset.skins.empty() || asset.meshes.empty() || asset.meshes[0].primitives.empty()) {
        out_error = "GLB missing skin or primary mesh primitive: " + glb_path;
        return false;
    }

    const auto& skin = asset.skins[0];
    const size_t n_bones = skin.joints.size();
    if (n_bones == 0 || n_bones > static_cast<size_t>(ae::anim::kMaxRigBones)) {
        out_error = "GLB skin joint count out of range: " + std::to_string(n_bones);
        return false;
    }

    std::unordered_map<size_t, int> node_to_bone;
    for (size_t b = 0; b < n_bones; ++b) node_to_bone[skin.joints[b]] = static_cast<int>(b);

    std::vector<int> parents(n_bones, -1);
    std::vector<std::string> names(n_bones);
    std::vector<Vec3> bind_local(n_bones);
    for (size_t b = 0; b < n_bones; ++b) {
        const auto& nd = asset.nodes[skin.joints[b]];
        names[b] = std::string(nd.name);
        if (const auto* trs = std::get_if<fastgltf::TRS>(&nd.transform)) {
            bind_local[b] = {trs->translation[0], trs->translation[1], trs->translation[2]};
        }
        for (size_t ch_idx : nd.children) {
            auto it = node_to_bone.find(ch_idx);
            if (it != node_to_bone.end()) parents[static_cast<size_t>(it->second)] = static_cast<int>(b);
        }
    }

    std::vector<Vec3> inv_bind(n_bones);
    if (skin.inverseBindMatrices.has_value()) {
        size_t cnt = 0;
        const auto* ibm_bytes = resolveGlbAccessorPtr(asset, skin.inverseBindMatrices.value(), cnt);
        if (ibm_bytes) {
            for (size_t b = 0; b < std::min(n_bones, cnt); ++b) {
                float mat[16];
                std::memcpy(mat, ibm_bytes + b * sizeof(mat), sizeof(mat));
                inv_bind[b] = {mat[12], mat[13], mat[14]};
            }
        }
    }

    const auto& prim = asset.meshes[0].primitives[0];
    const auto a_pos = prim.findAttribute("POSITION");
    const auto a_nrm = prim.findAttribute("NORMAL");
    const auto a_uv  = prim.findAttribute("TEXCOORD_0");
    const auto a_jnt = prim.findAttribute("JOINTS_0");
    const auto a_wgt = prim.findAttribute("WEIGHTS_0");
    if (a_pos == prim.attributes.end() || a_jnt == prim.attributes.end() ||
        a_wgt == prim.attributes.end() || !prim.indicesAccessor.has_value()) {
        out_error = "GLB mesh primitive missing POSITION/JOINTS_0/WEIGHTS_0/indices";
        return false;
    }

    size_t v_count = 0, n_count = 0, uv_count = 0, j_count = 0, w_count = 0, i_count = 0;
    const uint8_t* p_pos = resolveGlbAccessorPtr(asset, a_pos->accessorIndex, v_count);
    const uint8_t* p_nrm = (a_nrm != prim.attributes.end()) ? resolveGlbAccessorPtr(asset, a_nrm->accessorIndex, n_count) : nullptr;
    const uint8_t* p_uv  = (a_uv  != prim.attributes.end()) ? resolveGlbAccessorPtr(asset, a_uv->accessorIndex, uv_count) : nullptr;
    const uint8_t* p_jnt = resolveGlbAccessorPtr(asset, a_jnt->accessorIndex, j_count);
    const uint8_t* p_wgt = resolveGlbAccessorPtr(asset, a_wgt->accessorIndex, w_count);
    const uint8_t* p_idx = resolveGlbAccessorPtr(asset, prim.indicesAccessor.value(), i_count);

    if (!p_pos || !p_jnt || !p_wgt || !p_idx || v_count == 0 || i_count < 3) {
        out_error = "GLB buffer accessors invalid or empty";
        return false;
    }

    ae::geo::RawMesh raw_for_audit;
    raw_for_audit.positions.resize(v_count);
    raw_for_audit.normals.resize(v_count);
    raw_for_audit.indices.resize(i_count);

    for (size_t i = 0; i < v_count; ++i) {
        float xyz[3];
        std::memcpy(xyz, p_pos + i * 12, 12);
        raw_for_audit.positions[i] = {xyz[0], xyz[1], xyz[2]};
        if (p_nrm && i < n_count) {
            float nxyz[3];
            std::memcpy(nxyz, p_nrm + i * 12, 12);
            raw_for_audit.normals[i] = {nxyz[0], nxyz[1], nxyz[2]};
        } else {
            raw_for_audit.normals[i] = {0.0f, 1.0f, 0.0f};
        }
    }

    const auto idx_ct = asset.accessors[prim.indicesAccessor.value()].componentType;
    for (size_t i = 0; i < i_count; ++i) {
        if (idx_ct == fastgltf::ComponentType::UnsignedInt) {
            uint32_t v = 0;
            std::memcpy(&v, p_idx + i * 4, 4);
            raw_for_audit.indices[i] = v;
        } else if (idx_ct == fastgltf::ComponentType::UnsignedShort) {
            uint16_t v = 0;
            std::memcpy(&v, p_idx + i * 2, 2);
            raw_for_audit.indices[i] = v;
        } else {
            raw_for_audit.indices[i] = p_idx[i];
        }
    }

    const ae::geo::StaticTopoAudit topo_aud = ae::geo::auditStaticTopology(raw_for_audit, nullptr, false);
    const bool is_watertight = (topo_aud.nonManifoldEdges == 0 &&
                                topo_aud.openEdges == 0 &&
                                topo_aud.degenerateTris == 0 &&
                                topo_aud.invertedNormalTris == 0);
    const uint32_t t_count = static_cast<uint32_t>(i_count / 3);

    if (!policy.allow_fault_injection) {
        if (t_count < policy.min_triangles) {
            out_error = "GLB actor rejected low-detail mesh: tris=" + std::to_string(t_count);
            return false;
        }
        if (n_bones < policy.min_active_bones) {
            out_error = "GLB actor rejected under-rigged skeleton: bones=" + std::to_string(n_bones);
            return false;
        }
        if (policy.require_watertight && !is_watertight) {
            out_error = "GLB actor rejected non-watertight mesh";
            return false;
        }
    }

    SkinnedActorInstance inst;
    inst.actor_id_ = actor_id;
    inst.source_flags_ = AE_ACTOR_FLAG_GLB_SOURCE | AE_ACTOR_FLAG_DQS_SKINNED |
                         (is_watertight ? AE_ACTOR_FLAG_WATERTIGHT : 0u);
    inst.topo_.vertex_count = static_cast<uint32_t>(v_count);
    inst.topo_.triangle_count = t_count;
    inst.topo_.active_bone_count = static_cast<uint32_t>(n_bones);
    inst.topo_.non_manifold_edges = topo_aud.nonManifoldEdges;
    inst.topo_.open_edges = topo_aud.openEdges;
    inst.topo_.degenerate_tris = topo_aud.degenerateTris;
    inst.topo_.inverted_normal_tris = topo_aud.invertedNormalTris;
    inst.topo_.watertight = is_watertight;

    inst.rig_ = ae::anim::SkeletonRig::fromBindHierarchy(names, parents, bind_local, inv_bind, true);
    inst.bind_pos_.resize(v_count);
    inst.bind_nrm_.resize(v_count);
    inst.bind_uv_.resize(v_count);
    inst.bind_mat_.assign(v_count, AE_MATERIAL_ID_DEFAULT_ACTOR);
    inst.joints_.resize(v_count);
    inst.weights_.resize(v_count);

    const auto j_ct = asset.accessors[a_jnt->accessorIndex].componentType;
    const auto w_ct = asset.accessors[a_wgt->accessorIndex].componentType;

    for (size_t i = 0; i < v_count; ++i) {
        inst.bind_pos_[i] = {raw_for_audit.positions[i].x,
                             raw_for_audit.positions[i].y,
                             raw_for_audit.positions[i].z};
        inst.bind_nrm_[i] = detNorm({raw_for_audit.normals[i].x,
                                     raw_for_audit.normals[i].y,
                                     raw_for_audit.normals[i].z});
        if (p_uv && i < uv_count) {
            float uv[2];
            std::memcpy(uv, p_uv + i * 8, 8);
            inst.bind_uv_[i] = {uv[0], uv[1]};
        } else {
            inst.bind_uv_[i] = {0.0f, 0.0f};
        }

        if (j_ct == fastgltf::ComponentType::UnsignedShort) {
            uint16_t jj[4];
            std::memcpy(jj, p_jnt + i * 8, 8);
            inst.joints_[i] = {jj[0], jj[1], jj[2], jj[3]};
        } else {
            inst.joints_[i] = {p_jnt[i * 4 + 0], p_jnt[i * 4 + 1], p_jnt[i * 4 + 2], p_jnt[i * 4 + 3]};
        }

        float wf[4] = {0, 0, 0, 0};
        if (w_ct == fastgltf::ComponentType::Float) {
            std::memcpy(wf, p_wgt + i * 16, 16);
        } else if (w_ct == fastgltf::ComponentType::UnsignedShort) {
            uint16_t ww[4];
            std::memcpy(ww, p_wgt + i * 8, 8);
            for (int k = 0; k < 4; ++k) wf[k] = static_cast<float>(ww[k]) / 65535.0f;
        } else {
            for (int k = 0; k < 4; ++k) wf[k] = static_cast<float>(p_wgt[i * 4 + static_cast<size_t>(k)]) / 255.0f;
        }
        const float sum = (wf[0] + wf[1]) + (wf[2] + wf[3]);
        if (sum > 1e-6f) {
            const float inv = 1.0f / sum;
            inst.weights_[i] = {wf[0] * inv, wf[1] * inv, wf[2] * inv, wf[3] * inv};
        } else {
            inst.joints_[i] = {0, 0, 0, 0};
            inst.weights_[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    inst.indices_ = std::move(raw_for_audit.indices);
    inst.skinned_verts_.resize(v_count);
    inst.bone_dqs_.resize(n_bones);
    inst.indexFootSoleVertices();
    out_actor = std::move(inst);
    return true;
}

bool SkinnedActorInstance::exportSkinnedGlb(const std::string& glb_path, std::string& out_error) const {
    out_error.clear();
    const size_t n_v = bind_pos_.size();
    const size_t n_i = indices_.size();
    const size_t n_b = rig_.bones.size();
    if (n_v == 0 || n_i == 0 || n_b == 0) {
        out_error = "Cannot export empty SkinnedActorInstance to GLB";
        return false;
    }

    std::vector<uint8_t> bin;
    bin.reserve(n_v * 52 + n_i * 4 + n_b * 64 + 256);

    float min_p[3] = {1e30f, 1e30f, 1e30f};
    float max_p[3] = {-1e30f, -1e30f, -1e30f};
    for (const auto& p : bind_pos_) {
        if (p.x < min_p[0]) min_p[0] = p.x;
        if (p.y < min_p[1]) min_p[1] = p.y;
        if (p.z < min_p[2]) min_p[2] = p.z;
        if (p.x > max_p[0]) max_p[0] = p.x;
        if (p.y > max_p[1]) max_p[1] = p.y;
        if (p.z > max_p[2]) max_p[2] = p.z;
    }

    auto pushBytes = [&](const void* src, size_t nbytes) -> std::pair<size_t, size_t> {
        const size_t off = alignBin4(bin);
        const auto* p = static_cast<const uint8_t*>(src);
        bin.insert(bin.end(), p, p + nbytes);
        return {off, nbytes};
    };

    std::vector<float> pos_f(n_v * 3), nrm_f(n_v * 3), uv_f(n_v * 2), wgt_f(n_v * 4);
    std::vector<uint16_t> jnt_u16(n_v * 4);
    for (size_t i = 0; i < n_v; ++i) {
        pos_f[i * 3 + 0] = bind_pos_[i].x;
        pos_f[i * 3 + 1] = bind_pos_[i].y;
        pos_f[i * 3 + 2] = bind_pos_[i].z;
        nrm_f[i * 3 + 0] = bind_nrm_[i].x;
        nrm_f[i * 3 + 1] = bind_nrm_[i].y;
        nrm_f[i * 3 + 2] = bind_nrm_[i].z;
        uv_f[i * 2 + 0]  = bind_uv_[i][0];
        uv_f[i * 2 + 1]  = bind_uv_[i][1];
        for (int k = 0; k < 4; ++k) {
            jnt_u16[i * 4 + static_cast<size_t>(k)] = joints_[i][static_cast<size_t>(k)];
            wgt_f[i * 4 + static_cast<size_t>(k)]   = weights_[i][static_cast<size_t>(k)];
        }
    }
    std::vector<float> ibm_f(n_b * 16, 0.0f);
    for (size_t b = 0; b < n_b; ++b) {
        ibm_f[b * 16 + 0]  = 1.0f;
        ibm_f[b * 16 + 5]  = 1.0f;
        ibm_f[b * 16 + 10] = 1.0f;
        ibm_f[b * 16 + 15] = 1.0f;
        ibm_f[b * 16 + 12] = rig_.invBindPos[b].x;
        ibm_f[b * 16 + 13] = rig_.invBindPos[b].y;
        ibm_f[b * 16 + 14] = rig_.invBindPos[b].z;
    }

    const auto bv_pos = pushBytes(pos_f.data(), pos_f.size() * sizeof(float));
    const auto bv_nrm = pushBytes(nrm_f.data(), nrm_f.size() * sizeof(float));
    const auto bv_uv  = pushBytes(uv_f.data(),  uv_f.size()  * sizeof(float));
    const auto bv_jnt = pushBytes(jnt_u16.data(), jnt_u16.size() * sizeof(uint16_t));
    const auto bv_wgt = pushBytes(wgt_f.data(), wgt_f.size() * sizeof(float));
    const auto bv_idx = pushBytes(indices_.data(), indices_.size() * sizeof(uint32_t));
    const auto bv_ibm = pushBytes(ibm_f.data(), ibm_f.size() * sizeof(float));
    alignBin4(bin);

    // Build node children lists (node 0 = mesh node, nodes 1..n_b = joint nodes)
    std::vector<std::vector<size_t>> children(n_b);
    for (size_t b = 0; b < n_b; ++b) {
        const int p = rig_.bones[b].parent;
        if (p >= 0 && static_cast<size_t>(p) < n_b) {
            children[static_cast<size_t>(p)].push_back(b + 1);
        }
    }

    std::ostringstream js;
    js << std::setprecision(9);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"ae::scene\"},";
    js << "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],";
    js << "\"nodes\":[{\"name\":\"actor_mesh\",\"mesh\":0,\"skin\":0}";
    for (size_t b = 0; b < n_b; ++b) {
        const auto& bn = rig_.bones[b];
        js << ",{\"name\":\"" << bn.name << "\",\"translation\":["
           << bn.bindLocalPos.x << "," << bn.bindLocalPos.y << "," << bn.bindLocalPos.z << "]";
        if (!children[b].empty()) {
            js << ",\"children\":[";
            for (size_t ci = 0; ci < children[b].size(); ++ci) {
                if (ci > 0) js << ",";
                js << children[b][ci];
            }
            js << "]";
        }
        js << "}";
    }
    js << "],\"skins\":[{\"inverseBindMatrices\":6,\"skeleton\":1,\"joints\":[";
    for (size_t b = 0; b < n_b; ++b) {
        if (b > 0) js << ",";
        js << (b + 1);
    }
    js << "]}],\"meshes\":[{\"name\":\"body\",\"primitives\":[{\"attributes\":{"
       << "\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],";
    js << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],";
    js << "\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << bv_pos.first << ",\"byteLength\":" << bv_pos.second << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_nrm.first << ",\"byteLength\":" << bv_nrm.second << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_uv.first  << ",\"byteLength\":" << bv_uv.second  << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_jnt.first << ",\"byteLength\":" << bv_jnt.second << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_wgt.first << ",\"byteLength\":" << bv_wgt.second << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_idx.first << ",\"byteLength\":" << bv_idx.second << ",\"target\":34963},"
       << "{\"buffer\":0,\"byteOffset\":" << bv_ibm.first << ",\"byteLength\":" << bv_ibm.second << "}],";
    js << "\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << n_v << ",\"type\":\"VEC3\","
       << "\"min\":[" << min_p[0] << "," << min_p[1] << "," << min_p[2] << "],"
       << "\"max\":[" << max_p[0] << "," << max_p[1] << "," << max_p[2] << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << n_v << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5126,\"count\":" << n_v << ",\"type\":\"VEC2\"},"
       << "{\"bufferView\":3,\"componentType\":5123,\"count\":" << n_v << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":4,\"componentType\":5126,\"count\":" << n_v << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":5,\"componentType\":5125,\"count\":" << n_i << ",\"type\":\"SCALAR\"},"
       << "{\"bufferView\":6,\"componentType\":5126,\"count\":" << n_b << ",\"type\":\"MAT4\"}]}";

    std::string json_str = js.str();
    while ((json_str.size() & 3u) != 0u) json_str.push_back(' ');

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json_str.size()) +
                               8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    glb.reserve(total_len);
    appendLe32(glb, 0x46546C67u); // "glTF"
    appendLe32(glb, 2u);
    appendLe32(glb, total_len);
    appendLe32(glb, static_cast<uint32_t>(json_str.size()));
    appendLe32(glb, 0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), json_str.begin(), json_str.end());
    appendLe32(glb, static_cast<uint32_t>(bin.size()));
    appendLe32(glb, 0x004E4942u); // "BIN\0"
    glb.insert(glb.end(), bin.begin(), bin.end());

    std::ofstream f(glb_path, std::ios::binary);
    if (!f) {
        out_error = "Failed to open GLB output file: " + glb_path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
    f.close();
    return f.good();
}

void SkinnedActorInstance::indexFootSoleVertices() {
    bone_hips_    = rig_.findBone("hips");
    bone_thigh_l_ = rig_.findBone("thigh_L");
    bone_shin_l_  = rig_.findBone("shin_L");
    bone_foot_l_  = rig_.findBone("foot_L");
    bone_toe_l_   = rig_.findBone("toe_L");
    bone_thigh_r_ = rig_.findBone("thigh_R");
    bone_shin_r_  = rig_.findBone("shin_R");
    bone_foot_r_  = rig_.findBone("foot_R");
    bone_toe_r_   = rig_.findBone("toe_R");

    if (bone_thigh_l_ >= 0 && bone_shin_l_ >= 0 && bone_foot_l_ >= 0) {
        thigh_len_l_ = detLen(rig_.bones[static_cast<size_t>(bone_shin_l_)].bindLocalPos);
        shin_len_l_  = detLen(rig_.bones[static_cast<size_t>(bone_foot_l_)].bindLocalPos);
    }
    if (bone_thigh_r_ >= 0 && bone_shin_r_ >= 0 && bone_foot_r_ >= 0) {
        thigh_len_r_ = detLen(rig_.bones[static_cast<size_t>(bone_shin_r_)].bindLocalPos);
        shin_len_r_  = detLen(rig_.bones[static_cast<size_t>(bone_foot_r_)].bindLocalPos);
    }

    foot_verts_l_.clear();
    foot_verts_r_.clear();
    sole_verts_l_.clear();
    sole_verts_r_.clear();

    const size_t n_v = bind_pos_.size();
    if (bone_foot_l_ >= 0 && bone_foot_r_ >= 0) {
        for (size_t i = 0; i < n_v; ++i) {
            float wl = 0.0f, wr = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int b = static_cast<int>(joints_[i][static_cast<size_t>(k)]);
                const float w = weights_[i][static_cast<size_t>(k)];
                if (b == bone_foot_l_ || (bone_toe_l_ >= 0 && b == bone_toe_l_)) wl += w;
                if (b == bone_foot_r_ || (bone_toe_r_ >= 0 && b == bone_toe_r_)) wr += w;
            }
            if (wl > 0.35f) foot_verts_l_.push_back(static_cast<uint32_t>(i));
            if (wr > 0.35f) foot_verts_r_.push_back(static_cast<uint32_t>(i));
        }
    }

    // Fallback for under-rigged fault mannequins: partition bottom vertices into L (x>=0) / R (x<0)
    if (foot_verts_l_.empty() || foot_verts_r_.empty()) {
        float min_y = 1e30f;
        for (const auto& p : bind_pos_) {
            if (p.y < min_y) min_y = p.y;
        }
        for (size_t i = 0; i < n_v; ++i) {
            if (bind_pos_[i].y <= min_y + 0.25f) {
                if (bind_pos_[i].x >= 0.0f) foot_verts_l_.push_back(static_cast<uint32_t>(i));
                else                        foot_verts_r_.push_back(static_cast<uint32_t>(i));
            }
        }
        if (foot_verts_l_.empty() && n_v > 0) foot_verts_l_.push_back(0u);
        if (foot_verts_r_.empty() && n_v > 0) foot_verts_r_.push_back(0u);
    }

    auto computeSole = [&](const std::vector<uint32_t>& fv, int foot_bone,
                           std::vector<uint32_t>& out_sole, Vec3& out_local) {
        float min_y = 1e30f;
        for (uint32_t vi : fv) {
            if (bind_pos_[vi].y < min_y) min_y = bind_pos_[vi].y;
        }
        float sx = 0.0f, sz = 0.0f;
        uint32_t cnt = 0;
        for (uint32_t vi : fv) {
            if (bind_pos_[vi].y <= min_y + 0.014f) {
                out_sole.push_back(vi);
                sx += bind_pos_[vi].x;
                sz += bind_pos_[vi].z;
                ++cnt;
            }
        }
        if (cnt == 0 && !fv.empty()) {
            out_sole.push_back(fv[0]);
            sx = bind_pos_[fv[0]].x;
            sz = bind_pos_[fv[0]].z;
            cnt = 1;
        }
        const float cx = (cnt > 0) ? (sx / static_cast<float>(cnt)) : 0.0f;
        const float cz = (cnt > 0) ? (sz / static_cast<float>(cnt)) : 0.0f;
        if (foot_bone >= 0 && static_cast<size_t>(foot_bone) < rig_.bones.size()) {
            const Vec3& fb = rig_.bones[static_cast<size_t>(foot_bone)].bindWorldPos;
            out_local = {cx - fb.x, min_y - fb.y, cz - fb.z};
        } else {
            out_local = {0.0f, -0.05f, 0.0f};
        }
    };

    computeSole(foot_verts_l_, bone_foot_l_, sole_verts_l_, sole_local_l_);
    computeSole(foot_verts_r_, bone_foot_r_, sole_verts_r_, sole_local_r_);
}

void SkinnedActorInstance::skinSubset(
    const std::vector<uint32_t>& vert_indices,
    const std::vector<AeDualQuat32>& dqs,
    std::vector<Vec3>& out_pos) const noexcept {
    out_pos.resize(vert_indices.size());
    const size_t n_b = dqs.size();
    for (size_t i = 0; i < vert_indices.size(); ++i) {
        const uint32_t vi = vert_indices[i];
        Vec3 n_tmp{};
        skinSingleVertexDqs(bind_pos_[vi], bind_nrm_[vi], joints_[vi], weights_[vi],
                            dqs.data(), n_b, out_pos[i], n_tmp);
    }
}

void SkinnedActorInstance::skinAllVerticesDeterministic(int num_threads, float extra_y_offset) noexcept {
    const size_t n_v = bind_pos_.size();
    const size_t n_b = bone_dqs_.size();
    skinned_verts_.resize(n_v);

    const int threads = (num_threads <= 1 || n_v < 256) ? 1 : std::min(num_threads, 16);

    auto worker = [&](size_t start, size_t end) noexcept {
        for (size_t i = start; i < end; ++i) {
            Vec3 wp{}, wn{};
            skinSingleVertexDqs(bind_pos_[i], bind_nrm_[i], joints_[i], weights_[i],
                                bone_dqs_.data(), n_b, wp, wn);
            wp.y += extra_y_offset;

            // Deterministic orthogonal tangent basis from world normal
            const Vec3 up_ref = (detAbs(wn.y) < 0.95f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
            const Vec3 tan = detNorm(ae::anim::cross(up_ref, wn), {1.0f, 0.0f, 0.0f});

            AeSceneVertex sv{};
            sv.pos[0] = wp.x; sv.pos[1] = wp.y; sv.pos[2] = wp.z;
            sv.u = bind_uv_[i][0];
            sv.norm[0] = wn.x; sv.norm[1] = wn.y; sv.norm[2] = wn.z;
            sv.v = bind_uv_[i][1];
            sv.tangent[0] = tan.x; sv.tangent[1] = tan.y; sv.tangent[2] = tan.z; sv.tangent[3] = 1.0f;
            sv.material_id = bind_mat_[i];
            sv.roughness = 0.58f;
            sv.metallic = (bind_mat_[i] == 1u) ? 0.85f : 0.12f;
            sv.contact_ao = 1.0f;
            skinned_verts_[i] = sv;
        }
    };

    if (threads == 1) {
        worker(0, n_v);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            const size_t s = (n_v * static_cast<size_t>(t)) / static_cast<size_t>(threads);
            const size_t e = (n_v * static_cast<size_t>(t + 1)) / static_cast<size_t>(threads);
            pool.emplace_back(worker, s, e);
        }
        for (auto& th : pool) th.join();
    }
}

void SkinnedActorInstance::stepAndSkin(
    uint32_t frame_index,
    const GroundField& ground,
    const ActorLocomotionCmd& cmd,
    float dt_sec,
    int num_threads,
    AeFootContactTelemetry& out_telemetry) {

    const GroundSample gs_root = ground.sample_ground(cmd.root_x, cmd.root_z);
    const float root_ground_y = gs_root.height - gs_root.snow_or_mud_sink_m;
    root_pos_ = {cmd.root_x, root_ground_y + cmd.inject_float_offset_m, cmd.root_z};
    root_yaw_ = cmd.root_yaw_rad;

    RigPose lp = rig_.bindPose();
    const Quat q_yaw = detAxisAngle({0.0f, 1.0f, 0.0f}, cmd.root_yaw_rad);
    lp.local[0].t = {cmd.root_x, 0.0f, cmd.root_z};
    lp.local[0].r = q_yaw;

    const float phase_rad = cmd.walk_phase * ae::core::kTwoPi;
    float s_ph = 0.0f, c_ph = 1.0f;
    ae::core::det_sincos(phase_rad, s_ph, c_ph);
    const float s_bob = detAbs(ae::core::det_sin(phase_rad * 2.0f));
    const float spd_k = clampf(cmd.speed_mps / 1.4f, 0.0f, 1.0f);
    const float crouch = clampf(cmd.crouch_weight, 0.0f, 1.0f);

    // Procedural locomotion + tactical crouch-cover body posture
    if (bone_hips_ >= 0) {
        const size_t ih = static_cast<size_t>(bone_hips_);
        lp.local[ih].t.y += root_ground_y - 0.16f * crouch + 0.018f * s_bob * spd_k * (1.0f - 0.6f * crouch);
        lp.local[ih].r = detAxisAngle({0.0f, 1.0f, 0.0f}, 0.06f * s_ph * spd_k);
    }

    auto setBoneRot = [&](const char* name, const Quat& q) {
        const int idx = rig_.findBone(name);
        if (idx >= 0) lp.local[static_cast<size_t>(idx)].r = q;
    };
    setBoneRot("spine",  detAxisAngle({1.0f, 0.0f, 0.0f}, (0.06f * spd_k + 0.18f * crouch)));
    setBoneRot("spine1", detAxisAngle({1.0f, 0.0f, 0.0f}, (0.04f * spd_k + 0.14f * crouch)));
    setBoneRot("chest",  detQuatNorm(detAxisAngle({0.0f, 1.0f, 0.0f}, -0.09f * s_ph * spd_k) *
                                     detAxisAngle({1.0f, 0.0f, 0.0f}, 0.08f * crouch)));
    setBoneRot("neck",   detAxisAngle({1.0f, 0.0f, 0.0f}, -0.14f * crouch));

    // Arm swing opposite to leg stride + cover brace
    setBoneRot("upper_arm_L", detQuatNorm(detAxisAngle({1.0f, 0.0f, 0.0f}, -0.32f * s_ph * spd_k - 0.35f * crouch) *
                                          detAxisAngle({0.0f, 0.0f, 1.0f}, 0.12f * crouch)));
    setBoneRot("forearm_L",   detAxisAngle({1.0f, 0.0f, 0.0f}, -0.35f - 0.55f * crouch));
    setBoneRot("upper_arm_R", detQuatNorm(detAxisAngle({1.0f, 0.0f, 0.0f}, +0.32f * s_ph * spd_k - 0.45f * crouch) *
                                          detAxisAngle({0.0f, 0.0f, 1.0f}, -0.12f * crouch)));
    setBoneRot("forearm_R",   detAxisAngle({1.0f, 0.0f, 0.0f}, -0.40f - 0.65f * crouch));

    // Base FK leg stride angles
    const float leg_amp = (0.34f * spd_k) * (1.0f - 0.35f * crouch);
    if (bone_thigh_l_ >= 0 && bone_shin_l_ >= 0) {
        lp.local[static_cast<size_t>(bone_thigh_l_)].r = detAxisAngle({1.0f, 0.0f, 0.0f}, -leg_amp * s_ph - 0.25f * crouch);
        const float kn_l = ((c_ph > 0.0f) ? (0.42f * c_ph * spd_k) : 0.08f) + 0.45f * crouch;
        lp.local[static_cast<size_t>(bone_shin_l_)].r  = detAxisAngle({1.0f, 0.0f, 0.0f}, kn_l);
    }
    if (bone_thigh_r_ >= 0 && bone_shin_r_ >= 0) {
        lp.local[static_cast<size_t>(bone_thigh_r_)].r = detAxisAngle({1.0f, 0.0f, 0.0f}, +leg_amp * s_ph - 0.25f * crouch);
        const float kn_r = ((-c_ph > 0.0f) ? (0.42f * (-c_ph) * spd_k) : 0.08f) + 0.45f * crouch;
        lp.local[static_cast<size_t>(bone_shin_r_)].r  = detAxisAngle({1.0f, 0.0f, 0.0f}, kn_r);
    }

    std::vector<Vec3> wp_pos;
    std::vector<Quat> wp_rot;
    detComputeFK(rig_, lp, wp_pos, wp_rot, &bone_dqs_, true);

    const bool has_biped_ik_bones =
        (bone_hips_ >= 0 && bone_thigh_l_ >= 0 && bone_shin_l_ >= 0 && bone_foot_l_ >= 0 &&
         bone_thigh_r_ >= 0 && bone_shin_r_ >= 0 && bone_foot_r_ >= 0);
    const bool use_ik = has_biped_ik_bones && !cmd.disable_foot_lock_ik;

    if (use_ik) {
        const Vec3 fwd = detNorm(q_yaw.rotate({0.0f, 0.0f, 1.0f}), {0.0f, 0.0f, 1.0f});

        // Compute current FK sole contact positions
        const Vec3 fk_sole_l = wp_pos[static_cast<size_t>(bone_foot_l_)] +
                               wp_rot[static_cast<size_t>(bone_foot_l_)].rotate(sole_local_l_);
        const Vec3 fk_sole_r = wp_pos[static_cast<size_t>(bone_foot_r_)] +
                               wp_rot[static_cast<size_t>(bone_foot_r_)].rotate(sole_local_r_);

        const bool fresh_lock_l = cmd.lock_left  && (!ik_mem_.prev_lock_l || !ik_mem_.initialized);
        const bool fresh_lock_r = cmd.lock_right && (!ik_mem_.prev_lock_r || !ik_mem_.initialized);

        Vec3 tgt_sole_l = fk_sole_l;
        Quat tgt_rot_l = q_yaw;
        if (cmd.lock_left) {
            if (fresh_lock_l) {
                const GroundSample gl = ground.sample_ground(fk_sole_l.x, fk_sole_l.z);
                ik_mem_.pin_sole_l = {fk_sole_l.x, gl.height - gl.snow_or_mud_sink_m, fk_sole_l.z};
                const Vec3 gn{gl.normal[0], gl.normal[1], gl.normal[2]};
                ik_mem_.pin_rot_l = detQuatNorm(detFromTo({0.0f, 1.0f, 0.0f}, gn) * q_yaw);
            }
            tgt_sole_l = ik_mem_.pin_sole_l;
            tgt_rot_l  = ik_mem_.pin_rot_l;
        } else {
            const GroundSample gl = ground.sample_ground(fk_sole_l.x, fk_sole_l.z);
            const float min_clear_y = (gl.height - gl.snow_or_mud_sink_m) + 0.045f + 0.075f * detAbs(c_ph);
            tgt_sole_l.y = (fk_sole_l.y > min_clear_y) ? fk_sole_l.y : min_clear_y;
            const Vec3 gn{gl.normal[0], gl.normal[1], gl.normal[2]};
            tgt_rot_l = detQuatNorm(detFromTo({0.0f, 1.0f, 0.0f}, gn) * q_yaw);
        }

        Vec3 tgt_sole_r = fk_sole_r;
        Quat tgt_rot_r = q_yaw;
        if (cmd.lock_right) {
            if (fresh_lock_r) {
                const GroundSample gr = ground.sample_ground(fk_sole_r.x, fk_sole_r.z);
                ik_mem_.pin_sole_r = {fk_sole_r.x, gr.height - gr.snow_or_mud_sink_m, fk_sole_r.z};
                const Vec3 gn{gr.normal[0], gr.normal[1], gr.normal[2]};
                ik_mem_.pin_rot_r = detQuatNorm(detFromTo({0.0f, 1.0f, 0.0f}, gn) * q_yaw);
            }
            tgt_sole_r = ik_mem_.pin_sole_r;
            tgt_rot_r  = ik_mem_.pin_rot_r;
        } else {
            const GroundSample gr = ground.sample_ground(fk_sole_r.x, fk_sole_r.z);
            const float min_clear_y = (gr.height - gr.snow_or_mud_sink_m) + 0.045f + 0.075f * detAbs(c_ph);
            tgt_sole_r.y = (fk_sole_r.y > min_clear_y) ? fk_sole_r.y : min_clear_y;
            const Vec3 gn{gr.normal[0], gr.normal[1], gr.normal[2]};
            tgt_rot_r = detQuatNorm(detFromTo({0.0f, 1.0f, 0.0f}, gn) * q_yaw);
        }
        ik_mem_.initialized = true;

        Vec3 tgt_ankle_l = tgt_sole_l - tgt_rot_l.rotate(sole_local_l_);
        Vec3 tgt_ankle_r = tgt_sole_r - tgt_rot_r.rotate(sole_local_r_);

        // Pelvis height compensation so both feet remain strictly inside analytical reach on steep slopes & stairs
        auto ensureReach = [&]() {
            const float max_r_l = (thigh_len_l_ + shin_len_l_) * 0.985f;
            const float max_r_r = (thigh_len_r_ + shin_len_r_) * 0.985f;
            float need_drop = 0.0f;
            auto checkLeg = [&](int b_thigh, float max_r, const Vec3& tgt_a) {
                const Vec3 h = wp_pos[static_cast<size_t>(b_thigh)];
                const float hsq = (tgt_a.x - h.x) * (tgt_a.x - h.x) + (tgt_a.z - h.z) * (tgt_a.z - h.z);
                const float rem = max_r * max_r - hsq;
                const float max_v = ae::core::det_sqrt((rem > 0.005f) ? rem : 0.005f);
                const float max_hip_y = tgt_a.y + max_v;
                if (h.y > max_hip_y) {
                    const float d = h.y - max_hip_y;
                    if (d > need_drop) need_drop = d;
                }
            };
            checkLeg(bone_thigh_l_, max_r_l, tgt_ankle_l);
            checkLeg(bone_thigh_r_, max_r_r, tgt_ankle_r);
            if (need_drop > 0.0f) {
                const float blend = clampf(dt_sec * 18.0f, 0.0f, 1.0f);
                const float sm = ik_mem_.smoothed_pelvis_drop + (need_drop - ik_mem_.smoothed_pelvis_drop) * blend;
                ik_mem_.smoothed_pelvis_drop = (need_drop > sm) ? need_drop : sm;
                lp.local[static_cast<size_t>(bone_hips_)].t.y -= need_drop;
                detComputeFK(rig_, lp, wp_pos, wp_rot, nullptr, false);
            } else {
                const float blend = clampf(dt_sec * 10.0f, 0.0f, 1.0f);
                ik_mem_.smoothed_pelvis_drop *= (1.0f - blend);
            }
        };

        ensureReach();

        // Analytical 2-Bone IK + closed-loop sole-vertex micro-closure iterations for sub-0.1mm grounding & slip!
        std::vector<Vec3> foot_tmp;
        bool pinned_low_l = !fresh_lock_l;
        bool pinned_low_r = !fresh_lock_r;
        for (int iter = 0; iter < 8; ++iter) {
            ensureReach();
            solveDetTwoBoneRigIK(rig_, lp, wp_pos, wp_rot,
                                 bone_thigh_l_, bone_shin_l_, bone_foot_l_, bone_toe_l_,
                                 thigh_len_l_, shin_len_l_, tgt_ankle_l, fwd, tgt_rot_l);
            solveDetTwoBoneRigIK(rig_, lp, wp_pos, wp_rot,
                                 bone_thigh_r_, bone_shin_r_, bone_foot_r_, bone_toe_r_,
                                 thigh_len_r_, shin_len_r_, tgt_ankle_r, fwd, tgt_rot_r);
            detComputeFK(rig_, lp, wp_pos, wp_rot, &bone_dqs_, true);

            if (iter == 7) break;

            // Measure actual DQS-skinned lowest foot vertex and lock/close exact contact point!
            float max_closure_err = 0.0f;
            auto refineStanceFoot = [&](bool is_locked, bool& io_pinned_low, const std::vector<uint32_t>& fv,
                                        Vec3& io_pin_sole, Vec3& io_ankle) {
                if (!is_locked || fv.empty()) return;
                skinSubset(fv, bone_dqs_, foot_tmp);
                size_t best_k = 0;
                float min_y = 1e30f;
                for (size_t k = 0; k < foot_tmp.size(); ++k) {
                    if (foot_tmp[k].y < min_y) {
                        min_y = foot_tmp[k].y;
                        best_k = k;
                    }
                }
                const Vec3 low = foot_tmp[best_k];
                if (!io_pinned_low) {
                    // On stance entry, anchor pin_sole exactly at the actual lowest skinned vertex XZ
                    const GroundSample gs_low = ground.sample_ground(low.x, low.z);
                    io_pin_sole = {low.x, gs_low.height - gs_low.snow_or_mud_sink_m, low.z};
                    io_pinned_low = true;
                }
                const GroundSample gs_pin = ground.sample_ground(io_pin_sole.x, io_pin_sole.z);
                const float desired_y = gs_pin.height - gs_pin.snow_or_mud_sink_m;
                const float dx = io_pin_sole.x - low.x;
                const float dy = desired_y - low.y;
                const float dz = io_pin_sole.z - low.z;
                const float err = ae::core::det_sqrt((dx * dx + dy * dy) + dz * dz);
                if (err > max_closure_err) max_closure_err = err;
                io_ankle.x += dx;
                io_ankle.y += dy;
                io_ankle.z += dz;
            };

            refineStanceFoot(cmd.lock_left,  pinned_low_l, foot_verts_l_, ik_mem_.pin_sole_l, tgt_ankle_l);
            refineStanceFoot(cmd.lock_right, pinned_low_r, foot_verts_r_, ik_mem_.pin_sole_r, tgt_ankle_r);
            if (max_closure_err < 2.0e-5f) break; // converged within 0.02 mm
        }
    } else if (has_biped_ik_bones && cmd.disable_foot_lock_ik) {
        // Naive vertical-only capsule grounding without 2-Bone Foot-Lock IK:
        // Keeps the stance foot touching the surface vertically while skating horizontally with root velocity.
        std::vector<Vec3> foot_tmp;
        const std::vector<uint32_t>& ref_fv = cmd.lock_left ? foot_verts_l_ : foot_verts_r_;
        if (!ref_fv.empty()) {
            skinSubset(ref_fv, bone_dqs_, foot_tmp);
            size_t best_k = 0;
            float min_y = 1e30f;
            for (size_t k = 0; k < foot_tmp.size(); ++k) {
                if (foot_tmp[k].y < min_y) {
                    min_y = foot_tmp[k].y;
                    best_k = k;
                }
            }
            const Vec3 low = foot_tmp[best_k];
            const GroundSample gs_low = ground.sample_ground(low.x, low.z);
            const float dy = (gs_low.height - gs_low.snow_or_mud_sink_m) - low.y;
            lp.local[static_cast<size_t>(bone_hips_)].t.y += dy;
            detComputeFK(rig_, lp, wp_pos, wp_rot, &bone_dqs_, true);
        }
    }

    // Apply optional fault float offset to bone dual quaternions so GPU DQS and CPU vertices match 1:1
    if (cmd.inject_float_offset_m != 0.0f) {
        for (size_t i = 0; i < bone_dqs_.size(); ++i) {
            const Vec3 pos_shifted = {wp_pos[i].x, wp_pos[i].y + cmd.inject_float_offset_m, wp_pos[i].z};
            const Vec3 skin_t = pos_shifted + wp_rot[i].rotate(rig_.invBindPos[i]);
            bone_dqs_[i] = packDq(wp_rot[i], skin_t);
        }
    }

    // Full deterministic 32-bone DQS vertex skinning across all vertices (1T == 8T bit-exact!)
    skinAllVerticesDeterministic(num_threads, 0.0f);

    // Compute world bounding sphere from final skinned vertices
    {
        float min_x = 1e30f, min_y = 1e30f, min_z = 1e30f;
        float max_x = -1e30f, max_y = -1e30f, max_z = -1e30f;
        for (const auto& sv : skinned_verts_) {
            if (sv.pos[0] < min_x) min_x = sv.pos[0];
            if (sv.pos[1] < min_y) min_y = sv.pos[1];
            if (sv.pos[2] < min_z) min_z = sv.pos[2];
            if (sv.pos[0] > max_x) max_x = sv.pos[0];
            if (sv.pos[1] > max_y) max_y = sv.pos[1];
            if (sv.pos[2] > max_z) max_z = sv.pos[2];
        }
        const float cx = 0.5f * (min_x + max_x);
        const float cy = 0.5f * (min_y + max_y);
        const float cz = 0.5f * (min_z + max_z);
        const float dx = max_x - cx, dy = max_y - cy, dz = max_z - cz;
        bound_sphere_ = {cx, cy, cz, ae::core::det_sqrt((dx * dx + dy * dy) + dz * dz)};
    }

    // Extract exact ground contact telemetry from FINAL DQS-skinned world vertices
    std::memset(&out_telemetry, 0, sizeof(out_telemetry));
    out_telemetry.frame_index = frame_index;
    out_telemetry.actor_id = actor_id_;
    out_telemetry.stance_mask = (cmd.lock_left ? AE_STANCE_LEFT : 0u) |
                                (cmd.lock_right ? AE_STANCE_RIGHT : 0u);
    out_telemetry.triangle_count = topo_.triangle_count;
    out_telemetry.active_bone_count = topo_.active_bone_count;
    out_telemetry.topology_flags = source_flags_ | (use_ik ? AE_ACTOR_FLAG_FOOT_LOCK_IK : 0u);

    auto measureFoot = [&](const std::vector<uint32_t>& fv,
                           bool is_locked,
                           bool& io_prev_lock,
                           Vec3& io_prev_contact,
                           float out_low[3],
                           float& out_ground_y,
                           uint32_t& out_surface,
                           float& out_sink_m,
                           float& out_raw_err_mm,
                           float& out_eff_err_mm,
                           float& out_slip_mm) {
        Vec3 low{cmd.root_x, root_pos_.y, cmd.root_z};
        if (!fv.empty()) {
            float min_y = 1e30f;
            for (uint32_t vi : fv) {
                const auto& sv = skinned_verts_[vi];
                if (sv.pos[1] < min_y) {
                    min_y = sv.pos[1];
                    low = {sv.pos[0], sv.pos[1], sv.pos[2]};
                }
            }
        }
        const GroundSample gs = ground.sample_ground(low.x, low.z);
        out_low[0] = low.x;
        out_low[1] = low.y;
        out_low[2] = low.z;
        out_ground_y = gs.height;
        out_surface = gs.surface_kind;
        out_sink_m = gs.snow_or_mud_sink_m;
        out_raw_err_mm = (low.y - gs.height) * 1000.0f;
        out_eff_err_mm = (low.y - (gs.height - gs.snow_or_mud_sink_m)) * 1000.0f;

        if (is_locked && io_prev_lock) {
            const float dx = low.x - io_prev_contact.x;
            const float dz = low.z - io_prev_contact.z;
            out_slip_mm = ae::core::det_sqrt(dx * dx + dz * dz) * 1000.0f;
        } else {
            out_slip_mm = 0.0f;
        }
        io_prev_lock = is_locked;
        io_prev_contact = low;
    };

    measureFoot(foot_verts_l_, cmd.lock_left, ik_mem_.prev_lock_l, ik_mem_.prev_contact_l,
                out_telemetry.foot_l_lowest_world, out_telemetry.foot_l_ground_y,
                out_telemetry.surface_kind_l, out_telemetry.foot_l_sink_m,
                out_telemetry.foot_l_vertical_err_mm, out_telemetry.foot_l_effective_err_mm,
                out_telemetry.foot_l_stance_slip_mm);

    measureFoot(foot_verts_r_, cmd.lock_right, ik_mem_.prev_lock_r, ik_mem_.prev_contact_r,
                out_telemetry.foot_r_lowest_world, out_telemetry.foot_r_ground_y,
                out_telemetry.surface_kind_r, out_telemetry.foot_r_sink_m,
                out_telemetry.foot_r_vertical_err_mm, out_telemetry.foot_r_effective_err_mm,
                out_telemetry.foot_r_stance_slip_mm);
}

} // namespace ae::scene
