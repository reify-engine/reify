// Wave 2 Track B: P0-07 — Real 32-Bone GLB -> ae::anim::SkeletonRig -> Vulkan 1.4 GPU DQS Skinning
// Loads hero_swordsman_lod0.glb and boss_oni_warlord_lod0.glb via fastgltf, builds SkeletonRig (32 bones),
// runs shaders/skin_dqs.comp on RTX PRO 6000, verifies exact CPU-vs-GPU vertex & helper-bone agreement,
// and renders both GPU-skinned characters + weapons + wet basalt floor with embedded 2K PBR textures.

#include "w2_common.hpp"
#include "ae/anim/skeleton.hpp"

#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <unordered_map>

namespace ae::w2 {

using namespace ae::gfx;

namespace {

struct alignas(16) GpuBindSkinVertex {
    float    pos_u[4];
    float    nrm_v[4];
    float    tan_sign[4];
    uint32_t joints[4];
    float    weights[4];
};
static_assert(sizeof(GpuBindSkinVertex) == 80);

struct alignas(16) GpuSkinnedVertex {
    float pos_u[4];
    float nrm_v[4];
    float tan_sign[4];
};
static_assert(sizeof(GpuSkinnedVertex) == 48);

struct alignas(16) GpuDualQuatBuf {
    float real[4];
    float dual[4];
};
static_assert(sizeof(GpuDualQuatBuf) == 32);

struct alignas(16) SkinPushConst {
    uint32_t vertex_count;
    uint32_t bone_count;
};

struct alignas(16) DrawPushConst {
    float    model[16];
    uint32_t use_textures;
    uint32_t has_emissive;
    uint32_t mat_id;
    uint32_t pad0;
};

struct LoadedTex {
    uint32_t w = 1, h = 1;
    std::vector<uint8_t> rgba{255, 255, 255, 255};
};

struct LoadedGlbCharacter {
    std::string name;
    ae::anim::SkeletonRig rig;
    std::vector<GpuBindSkinVertex> bodyBindVerts;
    std::vector<uint32_t>          bodyIndices;
    std::vector<ae::anim::Vec3>    cpuBindPos;
    std::vector<ae::anim::Vec3>    cpuBindNrm;
    std::vector<std::array<uint16_t, 4>> cpuJoints;
    std::vector<std::array<float, 4>>    cpuWeights;
    uint32_t helperBoneVertCount = 0; // Vertices with non-zero weight on joints 26..31!

    bool hasWeapon = false;
    int  weaponParentBone = -1;
    ae::anim::Vec3 weaponLocalPos{};
    ae::anim::Quat weaponLocalRot = ae::anim::Quat::identity();
    std::vector<GpuSkinnedVertex> weaponVerts;
    std::vector<uint32_t>         weaponIndices;

    LoadedTex bodyAlb, bodyNrm, bodyOrm, bodyEmi;
    bool bodyHasEmi = false;
    LoadedTex weapAlb, weapNrm, weapOrm, weapEmi;
    bool weapHasEmi = false;
};

const uint8_t* resolveBufferBytes(const fastgltf::Asset& asset, size_t bvIdx, size_t& outLen) {
    const auto& bv = asset.bufferViews[bvIdx];
    const auto& buf = asset.buffers[bv.bufferIndex];
    const uint8_t* base = nullptr;
    if (const auto* arr = std::get_if<fastgltf::sources::Array>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(arr->bytes.data());
    } else if (const auto* vec = std::get_if<fastgltf::sources::Vector>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(vec->bytes.data());
    } else if (const auto* view = std::get_if<fastgltf::sources::ByteView>(&buf.data)) {
        base = reinterpret_cast<const uint8_t*>(view->bytes.data());
    }
    if (!base) { outLen = 0; return nullptr; }
    outLen = bv.byteLength;
    return base + bv.byteOffset;
}

const uint8_t* resolveAccessorPtr(const fastgltf::Asset& asset, size_t accIdx, size_t& outCount) {
    const auto& acc = asset.accessors[accIdx];
    outCount = acc.count;
    size_t bvLen = 0;
    const uint8_t* p = resolveBufferBytes(asset, acc.bufferViewIndex.value(), bvLen);
    return p ? (p + acc.byteOffset) : nullptr;
}

LoadedTex decodeGlbTexture(const fastgltf::Asset& asset, size_t texIdx) {
    LoadedTex lt;
    if (texIdx >= asset.textures.size() || !asset.textures[texIdx].imageIndex.has_value()) return lt;
    const auto& img = asset.images[asset.textures[texIdx].imageIndex.value()];
    const uint8_t* pngData = nullptr;
    size_t pngLen = 0;
    if (const auto* bv = std::get_if<fastgltf::sources::BufferView>(&img.data)) {
        pngData = resolveBufferBytes(asset, bv->bufferViewIndex, pngLen);
    } else if (const auto* arr = std::get_if<fastgltf::sources::Array>(&img.data)) {
        pngData = reinterpret_cast<const uint8_t*>(arr->bytes.data());
        pngLen = arr->bytes.size();
    } else if (const auto* bv2 = std::get_if<fastgltf::sources::ByteView>(&img.data)) {
        pngData = reinterpret_cast<const uint8_t*>(bv2->bytes.data());
        pngLen = bv2->bytes.size();
    }
    if (pngData && pngLen > 0) {
        decode_png_memory_rgba8(pngData, pngLen, lt.w, lt.h, lt.rgba);
    }
    return lt;
}

LoadedGlbCharacter loadGlbCharacter(const std::string& glbPath, const std::string& tag) {
    LoadedGlbCharacter ch;
    ch.name = tag;
    fastgltf::Parser parser;
    auto data = fastgltf::GltfDataBuffer::FromPath(glbPath);
    if (data.error() != fastgltf::Error::None) {
        std::fprintf(stderr, "[P0-07] Cannot open GLB %s\n", glbPath.c_str());
        std::exit(1);
    }
    auto assetExp = parser.loadGltfBinary(data.get(), std::filesystem::path(glbPath).parent_path(), fastgltf::Options::None);
    if (assetExp.error() != fastgltf::Error::None) {
        std::fprintf(stderr, "[P0-07] Failed to parse GLB %s\n", glbPath.c_str());
        std::exit(1);
    }
    const auto& asset = assetExp.get();

    // 1. Parse 32-bone Skin + Node Hierarchy + InverseBindMatrices directly from GLB!
    if (asset.skins.empty()) {
        std::fprintf(stderr, "[P0-07] GLB %s has no skin!\n", glbPath.c_str());
        std::exit(1);
    }
    const auto& skin = asset.skins[0];
    const size_t nBones = skin.joints.size();
    std::unordered_map<size_t, int> nodeToBone;
    for (size_t b = 0; b < nBones; ++b) nodeToBone[skin.joints[b]] = static_cast<int>(b);

    std::vector<int> parents(nBones, -1);
    std::vector<std::string> names(nBones);
    std::vector<ae::anim::Vec3> bindLocal(nBones);
    for (size_t b = 0; b < nBones; ++b) {
        size_t nodeIdx = skin.joints[b];
        const auto& nd = asset.nodes[nodeIdx];
        names[b] = nd.name;
        if (const auto* trs = std::get_if<fastgltf::TRS>(&nd.transform)) {
            bindLocal[b] = {trs->translation[0], trs->translation[1], trs->translation[2]};
        }
        for (size_t childIdx : nd.children) {
            auto it = nodeToBone.find(childIdx);
            if (it != nodeToBone.end()) parents[it->second] = static_cast<int>(b);
            else if (asset.nodes[childIdx].meshIndex.has_value() && asset.nodes[childIdx].meshIndex.value() == 1) {
                ch.hasWeapon = true;
                ch.weaponParentBone = static_cast<int>(b);
                if (const auto* wtrs = std::get_if<fastgltf::TRS>(&asset.nodes[childIdx].transform)) {
                    ch.weaponLocalPos = {wtrs->translation[0], wtrs->translation[1], wtrs->translation[2]};
                    ch.weaponLocalRot = {wtrs->rotation[0], wtrs->rotation[1], wtrs->rotation[2], wtrs->rotation[3]};
                }
            }
        }
    }

    std::vector<ae::anim::Vec3> invBindT(nBones);
    if (skin.inverseBindMatrices.has_value()) {
        size_t cnt = 0;
        const auto* ibmF = reinterpret_cast<const float*>(resolveAccessorPtr(asset, skin.inverseBindMatrices.value(), cnt));
        for (size_t b = 0; b < std::min(nBones, cnt); ++b) {
            invBindT[b] = {ibmF[b * 16 + 12], ibmF[b * 16 + 13], ibmF[b * 16 + 14]};
        }
    }
    ch.rig = ae::anim::SkeletonRig::fromBindHierarchy(names, parents, bindLocal, invBindT, true);

    // 2. Parse Body Skinned Mesh (mesh 0)
    {
        const auto& prim = asset.meshes[0].primitives[0];
        auto aPos = prim.findAttribute("POSITION");
        auto aNrm = prim.findAttribute("NORMAL");
        auto aTan = prim.findAttribute("TANGENT");
        auto aUv  = prim.findAttribute("TEXCOORD_0");
        auto aJnt = prim.findAttribute("JOINTS_0");
        auto aWgt = prim.findAttribute("WEIGHTS_0");
        size_t nV = 0, dummy = 0;
        const auto* pPos = reinterpret_cast<const float*>(resolveAccessorPtr(asset, aPos->accessorIndex, nV));
        const auto* pNrm = reinterpret_cast<const float*>(resolveAccessorPtr(asset, aNrm->accessorIndex, dummy));
        const auto* pTan = reinterpret_cast<const float*>(resolveAccessorPtr(asset, aTan->accessorIndex, dummy));
        const auto* pUv  = reinterpret_cast<const float*>(resolveAccessorPtr(asset, aUv->accessorIndex, dummy));

        const auto& jAcc = asset.accessors[aJnt->accessorIndex];
        const auto& wAcc = asset.accessors[aWgt->accessorIndex];
        const uint8_t* pJntRaw = resolveAccessorPtr(asset, aJnt->accessorIndex, dummy);
        const uint8_t* pWgtRaw = resolveAccessorPtr(asset, aWgt->accessorIndex, dummy);

        ch.bodyBindVerts.resize(nV);
        ch.cpuBindPos.resize(nV);
        ch.cpuBindNrm.resize(nV);
        ch.cpuJoints.resize(nV);
        ch.cpuWeights.resize(nV);

        for (size_t i = 0; i < nV; ++i) {
            GpuBindSkinVertex v{};
            v.pos_u[0] = pPos[3*i+0]; v.pos_u[1] = pPos[3*i+1]; v.pos_u[2] = pPos[3*i+2]; v.pos_u[3] = pUv[2*i+0];
            v.nrm_v[0] = pNrm[3*i+0]; v.nrm_v[1] = pNrm[3*i+1]; v.nrm_v[2] = pNrm[3*i+2]; v.nrm_v[3] = pUv[2*i+1];
            v.tan_sign[0] = pTan[4*i+0]; v.tan_sign[1] = pTan[4*i+1]; v.tan_sign[2] = pTan[4*i+2]; v.tan_sign[3] = pTan[4*i+3];

            bool usesHelper = false;
            float wSum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                uint16_t ji = 0;
                if (jAcc.componentType == fastgltf::ComponentType::UnsignedShort)
                    ji = reinterpret_cast<const uint16_t*>(pJntRaw)[4*i+k];
                else
                    ji = pJntRaw[4*i+k];
                float wf = 0.0f;
                if (wAcc.componentType == fastgltf::ComponentType::UnsignedShort)
                    wf = reinterpret_cast<const uint16_t*>(pWgtRaw)[4*i+k] / 65535.0f;
                else if (wAcc.componentType == fastgltf::ComponentType::UnsignedByte)
                    wf = pWgtRaw[4*i+k] / 255.0f;
                else
                    wf = reinterpret_cast<const float*>(pWgtRaw)[4*i+k];
                v.joints[k] = ji;
                v.weights[k] = wf;
                wSum += wf;
                if (ji >= 26 && wf > 1e-4f) usesHelper = true;
            }
            if (wSum > 1e-6f) {
                for (int k = 0; k < 4; ++k) v.weights[k] /= wSum;
            }
            if (usesHelper) ++ch.helperBoneVertCount;

            ch.bodyBindVerts[i] = v;
            ch.cpuBindPos[i] = {v.pos_u[0], v.pos_u[1], v.pos_u[2]};
            ch.cpuBindNrm[i] = {v.nrm_v[0], v.nrm_v[1], v.nrm_v[2]};
            ch.cpuJoints[i] = {static_cast<uint16_t>(v.joints[0]), static_cast<uint16_t>(v.joints[1]),
                               static_cast<uint16_t>(v.joints[2]), static_cast<uint16_t>(v.joints[3])};
            ch.cpuWeights[i] = {v.weights[0], v.weights[1], v.weights[2], v.weights[3]};
        }

        size_t nI = 0;
        const auto* pIdx = reinterpret_cast<const uint32_t*>(resolveAccessorPtr(asset, prim.indicesAccessor.value(), nI));
        ch.bodyIndices.assign(pIdx, pIdx + nI);

        const auto& mat = asset.materials[prim.materialIndex.value_or(0)];
        if (mat.pbrData.baseColorTexture.has_value())
            ch.bodyAlb = decodeGlbTexture(asset, mat.pbrData.baseColorTexture->textureIndex);
        if (mat.normalTexture.has_value())
            ch.bodyNrm = decodeGlbTexture(asset, mat.normalTexture->textureIndex);
        if (mat.pbrData.metallicRoughnessTexture.has_value())
            ch.bodyOrm = decodeGlbTexture(asset, mat.pbrData.metallicRoughnessTexture->textureIndex);
        if (mat.emissiveTexture.has_value()) {
            ch.bodyEmi = decodeGlbTexture(asset, mat.emissiveTexture->textureIndex);
            ch.bodyHasEmi = true;
        }
    }

    // 3. Parse Weapon Mesh (mesh 1 if present)
    if (ch.hasWeapon && asset.meshes.size() > 1) {
        const auto& prim = asset.meshes[1].primitives[0];
        size_t nV = 0, dummy = 0;
        const auto* pPos = reinterpret_cast<const float*>(resolveAccessorPtr(asset, prim.findAttribute("POSITION")->accessorIndex, nV));
        const auto* pNrm = reinterpret_cast<const float*>(resolveAccessorPtr(asset, prim.findAttribute("NORMAL")->accessorIndex, dummy));
        const auto* pTan = reinterpret_cast<const float*>(resolveAccessorPtr(asset, prim.findAttribute("TANGENT")->accessorIndex, dummy));
        const auto* pUv  = reinterpret_cast<const float*>(resolveAccessorPtr(asset, prim.findAttribute("TEXCOORD_0")->accessorIndex, dummy));
        ch.weaponVerts.resize(nV);
        for (size_t i = 0; i < nV; ++i) {
            GpuSkinnedVertex v{};
            v.pos_u[0] = pPos[3*i+0]; v.pos_u[1] = pPos[3*i+1]; v.pos_u[2] = pPos[3*i+2]; v.pos_u[3] = pUv[2*i+0];
            v.nrm_v[0] = pNrm[3*i+0]; v.nrm_v[1] = pNrm[3*i+1]; v.nrm_v[2] = pNrm[3*i+2]; v.nrm_v[3] = pUv[2*i+1];
            v.tan_sign[0] = pTan[4*i+0]; v.tan_sign[1] = pTan[4*i+1]; v.tan_sign[2] = pTan[4*i+2]; v.tan_sign[3] = pTan[4*i+3];
            ch.weaponVerts[i] = v;
        }
        size_t nI = 0;
        const auto* pIdx = reinterpret_cast<const uint32_t*>(resolveAccessorPtr(asset, prim.indicesAccessor.value(), nI));
        ch.weaponIndices.assign(pIdx, pIdx + nI);

        const auto& mat = asset.materials[prim.materialIndex.value_or(1)];
        if (mat.pbrData.baseColorTexture.has_value())
            ch.weapAlb = decodeGlbTexture(asset, mat.pbrData.baseColorTexture->textureIndex);
        if (mat.normalTexture.has_value())
            ch.weapNrm = decodeGlbTexture(asset, mat.normalTexture->textureIndex);
        if (mat.pbrData.metallicRoughnessTexture.has_value())
            ch.weapOrm = decodeGlbTexture(asset, mat.pbrData.metallicRoughnessTexture->textureIndex);
        if (mat.emissiveTexture.has_value()) {
            ch.weapEmi = decodeGlbTexture(asset, mat.emissiveTexture->textureIndex);
            ch.weapHasEmi = true;
        }
    }
    return ch;
}

TextureHandle uploadRgbaTexture(VulkanBackend& vk, const std::string& name, const LoadedTex& lt) {
    auto tex = vk.create_texture({name.c_str(), Format::RGBA8Unorm, lt.w, lt.h, 1, 1,
                                  TextureUsage::Sampled | TextureUsage::TransferDst}, 1);
    std::string stgName = name + "_stg";
    auto stg = vk.create_buffer({stgName.c_str(), lt.rgba.size(), BufferUsage::TransferSrc, MemoryHint::HostShared}, 3);
    std::memcpy(vk.get_buffer(stg).mapped, lt.rgba.data(), lt.rgba.size());
    VkCommandBuffer c = vk.begin_one_shot();
    VulkanBackend::cmd_transition_image(c, vk.get_texture(tex).img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {lt.w, lt.h, 1};
    vkCmdCopyBufferToImage(c, vk.get_buffer(stg).buf, vk.get_texture(tex).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    VulkanBackend::cmd_transition_image(c, vk.get_texture(tex).img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    vk.end_one_shot(c);
    vk.destroy_buffer(stg);
    return tex;
}

Mat4 mat4FromQuatTrans(const ae::anim::Quat& q, const ae::anim::Vec3& t) {
    ae::anim::Mat34 m = ae::anim::Mat34::fromRotTrans(q, t);
    Mat4 out{};
    // Mat34 is row-major 3x4; Vulkan GLSL mat4 is column-major
    out.m[0] = m.m[0][0]; out.m[4] = m.m[0][1]; out.m[8]  = m.m[0][2]; out.m[12] = m.m[0][3];
    out.m[1] = m.m[1][0]; out.m[5] = m.m[1][1]; out.m[9]  = m.m[1][2]; out.m[13] = m.m[1][3];
    out.m[2] = m.m[2][0]; out.m[6] = m.m[2][1]; out.m[10] = m.m[2][2]; out.m[14] = m.m[2][3];
    out.m[3] = 0.0f;      out.m[7] = 0.0f;      out.m[11] = 0.0f;      out.m[15] = 1.0f;
    return out;
}

ae::anim::RigPose buildHeroCombatPose(const ae::anim::SkeletonRig& rig, int variant) {
    ae::anim::RigPose p = rig.bindPose();
    auto R = [](ae::anim::Vec3 ax, float deg) { return ae::anim::Quat::fromAxisAngle(ae::anim::normalize(ax), deg * kPi / 180.0f); };
    if (variant == 0) {
        // Dynamic sword-ready combat stance exercising pauldrons, forearm twist, and skirt helpers!
        p.local[ae::anim::B_SPINE].r       = R({0, 1, 0}, -18.0f) * R({1, 0, 0}, 8.0f);
        p.local[ae::anim::B_CHEST].r       = R({0, 1, 0}, -16.0f);
        p.local[ae::anim::B_HEAD].r        = R({0, 1, 0}, 28.0f);
        p.local[ae::anim::B_UPPER_ARM_R].r = R({1, 0, 0}, -82.0f) * R({0, 0, 1}, -26.0f);
        p.local[ae::anim::B_FOREARM_R].r   = R({1, 0, 0}, -54.0f);
        p.local[ae::anim::B_HAND_R].r      = R({0, 1, 0}, 58.0f); // Drives forearm_twist_R helper!
        p.local[ae::anim::B_UPPER_ARM_L].r = R({1, 0, 0}, -46.0f) * R({0, 0, 1}, 24.0f);
        p.local[ae::anim::B_FOREARM_L].r   = R({1, 0, 0}, -68.0f);
        p.local[ae::anim::B_THIGH_L].r     = R({1, 0, 0}, -36.0f) * R({0, 0, 1}, 10.0f);
        p.local[ae::anim::B_SHIN_L].r      = R({1, 0, 0}, 42.0f);
        p.local[ae::anim::B_THIGH_R].r     = R({1, 0, 0}, 24.0f) * R({0, 0, 1}, -8.0f);
        p.local[ae::anim::B_SHIN_R].r      = R({1, 0, 0}, 26.0f);
    } else if (variant == 1) {
        // Extreme 135-deg knee crouch + 145-deg forearm twist (tests all 6 helper bones heavily)
        p.local[ae::anim::B_HIPS].t.y     *= 0.62f;
        p.local[ae::anim::B_THIGH_L].r     = R({1, 0, 0}, -95.0f);
        p.local[ae::anim::B_SHIN_L].r      = R({1, 0, 0}, 135.0f);
        p.local[ae::anim::B_THIGH_R].r     = R({1, 0, 0}, -95.0f);
        p.local[ae::anim::B_SHIN_R].r      = R({1, 0, 0}, 135.0f);
        p.local[ae::anim::B_UPPER_ARM_R].r = R({1, 0, 0}, -120.0f) * R({0, 0, 1}, -25.0f);
        p.local[ae::anim::B_HAND_R].r      = R({0, 1, 0}, 145.0f);
        p.local[ae::anim::B_UPPER_ARM_L].r = R({1, 0, 0}, -110.0f) * R({0, 0, 1}, 30.0f);
        p.local[ae::anim::B_HAND_L].r      = R({0, 1, 0}, -140.0f);
    } else {
        // Boss towering overhead warlord cleave stance
        p.local[ae::anim::B_SPINE].r       = R({0, 1, 0}, 22.0f) * R({1, 0, 0}, -6.0f);
        p.local[ae::anim::B_CHEST].r       = R({0, 1, 0}, 18.0f);
        p.local[ae::anim::B_HEAD].r        = R({0, 1, 0}, -30.0f) * R({1, 0, 0}, 10.0f);
        p.local[ae::anim::B_UPPER_ARM_R].r = R({1, 0, 0}, -126.0f) * R({0, 0, 1}, -32.0f);
        p.local[ae::anim::B_FOREARM_R].r   = R({1, 0, 0}, -38.0f);
        p.local[ae::anim::B_HAND_R].r      = R({0, 1, 0}, -64.0f);
        p.local[ae::anim::B_UPPER_ARM_L].r = R({1, 0, 0}, -58.0f) * R({0, 0, 1}, 34.0f);
        p.local[ae::anim::B_FOREARM_L].r   = R({1, 0, 0}, -56.0f);
        p.local[ae::anim::B_THIGH_L].r     = R({1, 0, 0}, -28.0f) * R({0, 0, 1}, 12.0f);
        p.local[ae::anim::B_SHIN_L].r      = R({1, 0, 0}, 32.0f);
        p.local[ae::anim::B_THIGH_R].r     = R({1, 0, 0}, 22.0f) * R({0, 0, 1}, -10.0f);
        p.local[ae::anim::B_SHIN_R].r      = R({1, 0, 0}, 20.0f);
    }
    return p;
}

} // namespace

GpuSkinningSuiteResult run_p0_07_gpu_skinning(VulkanDevice& dev,
                                              const std::string& heroGlbPath,
                                              const std::string& bossGlbPath,
                                              const std::filesystem::path& outDir) {
    GpuSkinningSuiteResult res{};
    auto& vk = dev.native();
    VkDevice d = vk.device();

    std::cout << "[P0-07] Loading real 32-bone GLBs into Vulkan 1.4 GPU DQS Skinning pipeline...\n";
    LoadedGlbCharacter hero = loadGlbCharacter(heroGlbPath, "hero_swordsman");
    LoadedGlbCharacter boss = loadGlbCharacter(bossGlbPath, "boss_oni_warlord");
    std::printf("  hero GLB: %zu verts, %zu tris, %d bones, %u helper-bone verts (j>=26)\n",
                hero.bodyBindVerts.size(), hero.bodyIndices.size() / 3, hero.rig.boneCount(), hero.helperBoneVertCount);
    std::printf("  boss GLB: %zu verts, %zu tris, %d bones, %u helper-bone verts (j>=26)\n",
                boss.bodyBindVerts.size(), boss.bodyIndices.size() / 3, boss.rig.boneCount(), boss.helperBoneVertCount);

    struct GpuChar {
        BufferHandle bBind, bDQ, bOut, bIdx;
        BufferHandle bWVert, bWIdx;
        TextureHandle tAlb, tNrm, tOrm, tEmi;
        TextureHandle tWAlb, tWNrm, tWOrm, tWEmi;
        VkDescriptorSet dsSkin = VK_NULL_HANDLE;
        VkDescriptorSet dsDrawBody = VK_NULL_HANDLE;
        VkDescriptorSet dsDrawWeap = VK_NULL_HANDLE;
    };

    const uint32_t W = 1920, H = 1080;
    auto tColor = vk.create_texture({"p07_color", Format::RGBA8Unorm, W, H, 1, 1,
                                     TextureUsage::ColorTarget | TextureUsage::TransferSrc}, 1);
    auto tDepth = vk.create_texture({"p07_depth", Format::D32Float, W, H, 1, 1, TextureUsage::DepthTarget}, 1);
    auto bUbo   = vk.create_buffer({"p07_ubo", sizeof(GpuFrameUbo), BufferUsage::Uniform, MemoryHint::HostShared}, 4);
    auto bStats = vk.create_buffer({"p07_stats", sizeof(GpuCullStats),
                                    BufferUsage::Storage | BufferUsage::TransferDst | BufferUsage::TransferSrc, MemoryHint::DeviceLocal}, 4);

    // Arena floor mesh (2 triangles, procedural material index 0 via common.glsl)
    std::vector<GpuSkinnedVertex> floorVerts(4);
    float fSz = 14.0f;
    float fC[4][2] = {{-fSz, -fSz}, {fSz, -fSz}, {fSz, fSz}, {-fSz, fSz}};
    for (int i = 0; i < 4; ++i) {
        floorVerts[i] = {{fC[i][0], 0.0f, fC[i][1], 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}};
    }
    std::vector<uint32_t> floorIdx = {0, 2, 1, 0, 3, 2};
    auto bFloorV = vk.create_buffer({"floor_v", floorVerts.size() * sizeof(GpuSkinnedVertex),
                                     BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    auto bFloorI = vk.create_buffer({"floor_i", floorIdx.size() * sizeof(uint32_t),
                                     BufferUsage::Index | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
    vk.upload_buffer(bFloorV, floorVerts.data(), floorVerts.size() * sizeof(GpuSkinnedVertex));
    vk.upload_buffer(bFloorI, floorIdx.data(), floorIdx.size() * sizeof(uint32_t));

    // Dramatic warm/cool point lights for Hero + Boss showdown
    std::vector<GpuLight> lights(8);
    lights[0] = {{ 2.8f, 3.2f,  3.2f, 12.0f}, {1.00f, 0.78f, 0.56f, 22.0f}};
    lights[1] = {{-3.4f, 3.6f,  2.8f, 13.0f}, {1.00f, 0.42f, 0.28f, 24.0f}};
    lights[2] = {{ 0.0f, 2.2f, -3.5f, 11.0f}, {0.40f, 0.62f, 1.00f, 18.0f}};
    lights[3] = {{-1.8f, 1.2f,  1.8f,  7.0f}, {1.00f, 0.65f, 0.35f,  9.0f}};
    lights[4] = {{ 1.6f, 1.5f,  1.5f,  7.0f}, {0.55f, 0.78f, 1.00f,  8.0f}};
    lights[5] = {{ 0.0f, 4.8f,  0.5f, 14.0f}, {0.92f, 0.90f, 1.00f, 14.0f}};
    lights[6] = {{-4.5f, 1.4f, -1.2f,  9.0f}, {1.00f, 0.30f, 0.18f, 12.0f}};
    lights[7] = {{ 4.5f, 1.4f, -1.2f,  9.0f}, {0.35f, 0.58f, 1.00f, 11.0f}};
    BufferHandle bLights{};
    {
        std::string lightErr;
        if (!vk.create_and_upload_lights(lights.data(), uint32_t(lights.size()), sizeof(GpuLight), bLights, lightErr)) {
            fprintf(stderr, "[P1-03] p07 light upload rejected: %s\n", lightErr.c_str());
            return res;
        }
    }

    LoadedTex whiteTex{1, 1, {255, 255, 255, 255}};
    auto tDummy = uploadRgbaTexture(vk, "p07_dummy", whiteTex);

    // RenderPass & Framebuffer
    VkAttachmentDescription atts[2]{};
    atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    atts[1].format = VK_FORMAT_D32_SFLOAT;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference dref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1; sub.pColorAttachments = &cref;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 2; rpci.pAttachments = atts;
    rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateRenderPass(d, &rpci, nullptr, &rp));
    VkImageView fbv[2] = {vk.get_texture(tColor).view, vk.get_texture(tDepth).view};
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp; fbci.attachmentCount = 2; fbci.pAttachments = fbv;
    fbci.width = W; fbci.height = H; fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateFramebuffer(d, &fbci, nullptr, &fb));

    // Pipelines: 1) skin_dqs.comp, 2) skinned_pbr.vert + skinned_pbr.frag
    VkDescriptorPool pool = make_desc_pool(d, 32);
    VkDescriptorSetLayout dslSkin = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    });
    VkPipelineLayout plSkin = make_pipe_layout(d, dslSkin, sizeof(SkinPushConst), VK_SHADER_STAGE_COMPUTE_BIT);
    VkPipeline pipeSkin = make_compute_pipe(vk, plSkin, "skin_dqs.comp.spv");

    VkDescriptorSetLayout dslDraw = make_dsl(d, {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    });
    VkPipelineLayout plDraw = make_pipe_layout(d, dslDraw, sizeof(DrawPushConst),
                                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
    VkPipeline pipeDraw = VK_NULL_HANDLE;
    {
        VkShaderModule mv = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/skinned_pbr.vert.spv");
        VkShaderModule mf = vk.load_spv_file(std::string(AE_SHADER_SPV_DIR) + "/skinned_pbr.frag.spv");
        VkPipelineShaderStageCreateInfo stgs[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, mv, "main", nullptr},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, mf, "main", nullptr},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vps.viewportCount = 1; vps.pViewports = &vp; vps.scissorCount = 1; vps.pScissors = &sc;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_BACK_BIT;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z!
        VkPipelineColorBlendAttachmentState cba{}; cba.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1; cb.pAttachments = &cba;
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = stgs;
        gpci.pVertexInputState = &vi; gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vps; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms; gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb; gpci.layout = plDraw; gpci.renderPass = rp;
        W2_VK_OK(vkCreateGraphicsPipelines(d, vk.pipe_cache(), 1, &gpci, nullptr, &pipeDraw));
        vkDestroyShaderModule(d, mv, nullptr);
        vkDestroyShaderModule(d, mf, nullptr);
    }

    auto bindDrawDs = [&](VkDescriptorSet ds, BufferHandle bVerts,
                          TextureHandle tA, TextureHandle tN, TextureHandle tO, TextureHandle tE) {
        write_buf_ds(d, ds, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, vk.get_buffer(bUbo).buf);
        write_buf_ds(d, ds, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(bVerts).buf);
        write_buf_ds(d, ds, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(bLights).buf);
        write_buf_ds(d, ds, 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(bStats).buf);
        write_img_ds(d, ds, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(tA).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.linear_sampler());
        write_img_ds(d, ds, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(tN).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.linear_sampler());
        write_img_ds(d, ds, 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(tO).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.linear_sampler());
        write_img_ds(d, ds, 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, vk.get_texture(tE).view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vk.linear_sampler());
    };

    auto uploadChar = [&](const LoadedGlbCharacter& ch) {
        GpuChar g{};
        std::string nBind = ch.name + "_bind", nDQ = ch.name + "_dq", nOut = ch.name + "_out", nIdx = ch.name + "_idx";
        g.bBind = vk.create_buffer({nBind.c_str(), ch.bodyBindVerts.size() * sizeof(GpuBindSkinVertex),
                                    BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
        g.bDQ   = vk.create_buffer({nDQ.c_str(), ae::anim::kMaxRigBones * sizeof(GpuDualQuatBuf),
                                    BufferUsage::Storage, MemoryHint::HostShared}, 4);
        g.bOut  = vk.create_buffer({nOut.c_str(), ch.bodyBindVerts.size() * sizeof(GpuSkinnedVertex),
                                    BufferUsage::Storage | BufferUsage::TransferSrc, MemoryHint::DeviceLocal}, 0);
        g.bIdx  = vk.create_buffer({nIdx.c_str(), ch.bodyIndices.size() * sizeof(uint32_t),
                                    BufferUsage::Index | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
        vk.upload_buffer(g.bBind, ch.bodyBindVerts.data(), ch.bodyBindVerts.size() * sizeof(GpuBindSkinVertex));
        vk.upload_buffer(g.bIdx,  ch.bodyIndices.data(), ch.bodyIndices.size() * sizeof(uint32_t));

        g.tAlb = uploadRgbaTexture(vk, ch.name + "_alb", ch.bodyAlb);
        g.tNrm = uploadRgbaTexture(vk, ch.name + "_nrm", ch.bodyNrm);
        g.tOrm = uploadRgbaTexture(vk, ch.name + "_orm", ch.bodyOrm);
        g.tEmi = ch.bodyHasEmi ? uploadRgbaTexture(vk, ch.name + "_emi", ch.bodyEmi) : tDummy;

        g.dsSkin = alloc_ds(d, pool, dslSkin);
        write_buf_ds(d, g.dsSkin, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(g.bBind).buf);
        write_buf_ds(d, g.dsSkin, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(g.bDQ).buf);
        write_buf_ds(d, g.dsSkin, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vk.get_buffer(g.bOut).buf);

        g.dsDrawBody = alloc_ds(d, pool, dslDraw);
        bindDrawDs(g.dsDrawBody, g.bOut, g.tAlb, g.tNrm, g.tOrm, g.tEmi);

        if (ch.hasWeapon) {
            std::string nWV = ch.name + "_wv", nWI = ch.name + "_wi";
            g.bWVert = vk.create_buffer({nWV.c_str(), ch.weaponVerts.size() * sizeof(GpuSkinnedVertex),
                                         BufferUsage::Storage | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
            g.bWIdx  = vk.create_buffer({nWI.c_str(), ch.weaponIndices.size() * sizeof(uint32_t),
                                         BufferUsage::Index | BufferUsage::TransferDst, MemoryHint::DeviceLocal}, 0);
            vk.upload_buffer(g.bWVert, ch.weaponVerts.data(), ch.weaponVerts.size() * sizeof(GpuSkinnedVertex));
            vk.upload_buffer(g.bWIdx,  ch.weaponIndices.data(), ch.weaponIndices.size() * sizeof(uint32_t));
            g.tWAlb = uploadRgbaTexture(vk, ch.name + "_walb", ch.weapAlb);
            g.tWNrm = uploadRgbaTexture(vk, ch.name + "_wnrm", ch.weapNrm);
            g.tWOrm = uploadRgbaTexture(vk, ch.name + "_worm", ch.weapOrm);
            g.tWEmi = ch.weapHasEmi ? uploadRgbaTexture(vk, ch.name + "_wemi", ch.weapEmi) : tDummy;
            g.dsDrawWeap = alloc_ds(d, pool, dslDraw);
            bindDrawDs(g.dsDrawWeap, g.bWVert, g.tWAlb, g.tWNrm, g.tWOrm, g.tWEmi);
        }
        return g;
    };

    GpuChar gHero = uploadChar(hero);
    GpuChar gBoss = uploadChar(boss);
    VkDescriptorSet dsFloor = alloc_ds(d, pool, dslDraw);
    bindDrawDs(dsFloor, bFloorV, tDummy, tDummy, tDummy, tDummy);

    // =========================================================================
    // Part A: CPU vs GPU 32-Bone DQS Vertex & Helper-Bone Agreement Verification
    // =========================================================================
    auto verifyCpuVsGpu = [&](const LoadedGlbCharacter& ch, GpuChar& gc, const ae::anim::RigPose& pose,
                              double& outMaxPosErr, double& outMaxNrmErr, double& outHelperMaxPosErr,
                              double& outHelperMovedDist) {
        ae::anim::RigWorldPose wp;
        ch.rig.computeFK(pose, wp, true, true);
        std::vector<ae::anim::Vec3> cpuP, cpuN;
        ch.rig.skinVerticesCPU(ch.cpuBindPos.data(), ch.cpuBindNrm.data(),
                               ch.cpuJoints.data(), ch.cpuWeights.data(),
                               ch.bodyBindVerts.size(), wp, cpuP, cpuN);

        std::vector<GpuDualQuatBuf> dqBuf(ch.rig.boneCount());
        for (int b = 0; b < ch.rig.boneCount(); ++b) {
            dqBuf[b].real[0] = wp.skinDQ[b].real.x; dqBuf[b].real[1] = wp.skinDQ[b].real.y;
            dqBuf[b].real[2] = wp.skinDQ[b].real.z; dqBuf[b].real[3] = wp.skinDQ[b].real.w;
            dqBuf[b].dual[0] = wp.skinDQ[b].dual.x; dqBuf[b].dual[1] = wp.skinDQ[b].dual.y;
            dqBuf[b].dual[2] = wp.skinDQ[b].dual.z; dqBuf[b].dual[3] = wp.skinDQ[b].dual.w;
        }
        std::memcpy(vk.get_buffer(gc.bDQ).mapped, dqBuf.data(), dqBuf.size() * sizeof(GpuDualQuatBuf));

        VkCommandBuffer c = vk.begin_one_shot();
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSkin);
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, plSkin, 0, 1, &gc.dsSkin, 0, nullptr);
        SkinPushConst pc{static_cast<uint32_t>(ch.bodyBindVerts.size()), static_cast<uint32_t>(ch.rig.boneCount())};
        vkCmdPushConstants(c, plSkin, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(c, (pc.vertex_count + 63) / 64, 1, 1);
        vk.end_one_shot(c);

        std::vector<GpuSkinnedVertex> gpuOut(ch.bodyBindVerts.size());
        vk.readback_buffer(gc.bOut, gpuOut.data(), gpuOut.size() * sizeof(GpuSkinnedVertex));

        outMaxPosErr = 0.0; outMaxNrmErr = 0.0; outHelperMaxPosErr = 0.0; outHelperMovedDist = 0.0;
        for (size_t i = 0; i < gpuOut.size(); ++i) {
            double dx = gpuOut[i].pos_u[0] - cpuP[i].x;
            double dy = gpuOut[i].pos_u[1] - cpuP[i].y;
            double dz = gpuOut[i].pos_u[2] - cpuP[i].z;
            double pe = std::sqrt(dx*dx + dy*dy + dz*dz);
            double nx = gpuOut[i].nrm_v[0] - cpuN[i].x;
            double ny = gpuOut[i].nrm_v[1] - cpuN[i].y;
            double nz = gpuOut[i].nrm_v[2] - cpuN[i].z;
            double ne = std::sqrt(nx*nx + ny*ny + nz*nz);
            outMaxPosErr = std::max(outMaxPosErr, pe);
            outMaxNrmErr = std::max(outMaxNrmErr, ne);

            bool hasHelper = false;
            for (int k = 0; k < 4; ++k) if (ch.cpuJoints[i][k] >= 26 && ch.cpuWeights[i][k] > 1e-4f) hasHelper = true;
            if (hasHelper) {
                outHelperMaxPosErr = std::max(outHelperMaxPosErr, pe);
                double mx = gpuOut[i].pos_u[0] - ch.cpuBindPos[i].x;
                double my = gpuOut[i].pos_u[1] - ch.cpuBindPos[i].y;
                double mz = gpuOut[i].pos_u[2] - ch.cpuBindPos[i].z;
                outHelperMovedDist = std::max(outHelperMovedDist, std::sqrt(mx*mx + my*my + mz*mz));
            }
        }
    };

    double heroPosErr = 0, heroNrmErr = 0, heroHelperErr = 0, heroHelperMove = 0;
    double hero135PosErr = 0, hero135NrmErr = 0, hero135HelperErr = 0, hero135HelperMove = 0;
    double bossPosErr = 0, bossNrmErr = 0, bossHelperErr = 0, bossHelperMove = 0;

    auto heroPoseCombat = buildHeroCombatPose(hero.rig, 0);
    auto heroPose135    = buildHeroCombatPose(hero.rig, 1);
    auto bossPoseCleave = buildHeroCombatPose(boss.rig, 2);

    verifyCpuVsGpu(hero, gHero, heroPose135, hero135PosErr, hero135NrmErr, hero135HelperErr, hero135HelperMove);
    verifyCpuVsGpu(hero, gHero, heroPoseCombat, heroPosErr, heroNrmErr, heroHelperErr, heroHelperMove);
    verifyCpuVsGpu(boss, gBoss, bossPoseCleave, bossPosErr, bossNrmErr, bossHelperErr, bossHelperMove);

    std::printf("  [CPU vs GPU 32-Bone DQS]\n");
    std::printf("    hero_combat : max_pos_err=%.2e m, max_nrm_err=%.2e, helper_max_err=%.2e m (helper_moved=%.3f m)\n",
                heroPosErr, heroNrmErr, heroHelperErr, heroHelperMove);
    std::printf("    hero_135deg : max_pos_err=%.2e m, max_nrm_err=%.2e, helper_max_err=%.2e m (helper_moved=%.3f m)\n",
                hero135PosErr, hero135NrmErr, hero135HelperErr, hero135HelperMove);
    std::printf("    boss_cleave : max_pos_err=%.2e m, max_nrm_err=%.2e, helper_max_err=%.2e m (helper_moved=%.3f m)\n",
                bossPosErr, bossNrmErr, bossHelperErr, bossHelperMove);

    // =========================================================================
    // Part B: 120-Frame Vulkan 1.4 32-Bone GPU-Skinned Render + 3x Bit-Identity
    // =========================================================================
    ae::anim::RigWorldPose heroWp, bossWp;
    hero.rig.computeFK(heroPoseCombat, heroWp, true, true);
    boss.rig.computeFK(bossPoseCleave, bossWp, true, true);

    auto uploadPalette = [&](const ae::anim::RigWorldPose& wp, GpuChar& gc) {
        std::vector<GpuDualQuatBuf> dqBuf(wp.skinDQ.size());
        for (size_t b = 0; b < wp.skinDQ.size(); ++b) {
            dqBuf[b].real[0] = wp.skinDQ[b].real.x; dqBuf[b].real[1] = wp.skinDQ[b].real.y;
            dqBuf[b].real[2] = wp.skinDQ[b].real.z; dqBuf[b].real[3] = wp.skinDQ[b].real.w;
            dqBuf[b].dual[0] = wp.skinDQ[b].dual.x; dqBuf[b].dual[1] = wp.skinDQ[b].dual.y;
            dqBuf[b].dual[2] = wp.skinDQ[b].dual.z; dqBuf[b].dual[3] = wp.skinDQ[b].dual.w;
        }
        std::memcpy(vk.get_buffer(gc.bDQ).mapped, dqBuf.data(), dqBuf.size() * sizeof(GpuDualQuatBuf));
    };
    uploadPalette(heroWp, gHero);
    uploadPalette(bossWp, gBoss);

    // Hero stands on left-front facing Boss on right-back
    Mat4 heroWorld = mat4_trs({-1.05f, 0.0f, 0.35f},  0.52f, 0.0f, 1.0f);
    Mat4 bossWorld = mat4_trs({ 1.05f, 0.0f, -0.35f}, -0.48f, 0.0f, 1.0f);
    auto calcWeaponWorld = [&](const LoadedGlbCharacter& ch, const ae::anim::RigWorldPose& wp, const Mat4& charWorld) {
        int pb = ch.weaponParentBone;
        ae::anim::Quat wr = ae::anim::Quat::normalize(wp.rot[pb] * ch.weaponLocalRot);
        ae::anim::Vec3 wt = wp.pos[pb] + wp.rot[pb].rotate(ch.weaponLocalPos);
        return mat4_mul(charWorld, mat4FromQuatTrans(wr, wt));
    };
    Mat4 heroWeapWorld = calcWeaponWorld(hero, heroWp, heroWorld);
    Mat4 bossWeapWorld = calcWeaponWorld(boss, bossWp, bossWorld);

    GpuFrameUbo ubo{};
    Vec3 eye{0.15f, 1.85f, 5.10f};
    Vec3 target{0.05f, 1.32f, 0.0f};
    Mat4 view = mat4_look_at(eye, target, {0, 1, 0});
    Mat4 proj = mat4_perspective_vk_revz(36.0f * kPi / 180.0f, static_cast<float>(W) / H, 0.1f, 80.0f);
    Mat4 vp = mat4_mul(proj, view);
    std::memcpy(ubo.view, view.m, sizeof(view.m));
    std::memcpy(ubo.proj, proj.m, sizeof(proj.m));
    std::memcpy(ubo.view_proj, vp.m, sizeof(vp.m));
    ubo.cam_pos[0] = eye.x; ubo.cam_pos[1] = eye.y; ubo.cam_pos[2] = eye.z; ubo.cam_pos[3] = 1.5f;
    Vec3 sdir = norm3({-0.40f, 0.65f, 0.64f});
    ubo.sun_dir[0] = sdir.x; ubo.sun_dir[1] = sdir.y; ubo.sun_dir[2] = sdir.z; ubo.sun_dir[3] = 2.8f;
    ubo.sun_color[0] = 0.96f; ubo.sun_color[1] = 0.94f; ubo.sun_color[2] = 1.00f; ubo.sun_color[3] = 1.0f;
    ubo.width = W; ubo.height = H; ubo.light_count = static_cast<uint32_t>(lights.size());
    std::memcpy(vk.get_buffer(bUbo).mapped, &ubo, sizeof(ubo));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 3;
    VkQueryPool qp = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateQueryPool(d, &qpci, nullptr, &qp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = vk.cmd_pool(); cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    W2_VK_OK(vkAllocateCommandBuffers(d, &cbai, &cmd));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    W2_VK_OK(vkCreateFence(d, &fci, nullptr, &fence));

    auto runOneFrame = [&](double& outSkinMs, double& outDrawMs, double& outTotMs) {
        W2_VK_OK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        W2_VK_OK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qp, 0, 3);
        vkCmdFillBuffer(cmd, vk.get_buffer(bStats).buf, 0, sizeof(GpuCullStats), 0);
        VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(bStats).buf,
                                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                          VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

        // Pass 1: 32-Bone DQS Compute Skinning for Hero + Boss
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeSkin);
        auto dispatchSkin = [&](const LoadedGlbCharacter& ch, GpuChar& gc) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, plSkin, 0, 1, &gc.dsSkin, 0, nullptr);
            SkinPushConst pc{static_cast<uint32_t>(ch.bodyBindVerts.size()), static_cast<uint32_t>(ch.rig.boneCount())};
            vkCmdPushConstants(cmd, plSkin, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (pc.vertex_count + 63) / 64, 1, 1);
            VulkanBackend::cmd_buffer_barrier(cmd, vk.get_buffer(gc.bOut).buf,
                                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        };
        dispatchSkin(hero, gHero);
        dispatchSkin(boss, gBoss);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);

        // Pass 2: Skinned PBR Graphics Pass (Floor + Hero + Hero Weapon + Boss + Boss Weapon)
        VkClearValue cvs[2]{};
        cvs[0].color = {{0.045f, 0.040f, 0.062f, 1.0f}};
        cvs[1].depthStencil = {0.0f, 0};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rp; rpbi.framebuffer = fb; rpbi.renderArea = {{0, 0}, {W, H}};
        rpbi.clearValueCount = 2; rpbi.pClearValues = cvs;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeDraw);

        auto drawItem = [&](VkDescriptorSet ds, BufferHandle bI, uint32_t idxCnt,
                            const Mat4& M, uint32_t useTex, uint32_t hasEmi, uint32_t matId) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plDraw, 0, 1, &ds, 0, nullptr);
            DrawPushConst pc{};
            std::memcpy(pc.model, M.m, sizeof(M.m));
            pc.use_textures = useTex; pc.has_emissive = hasEmi; pc.mat_id = matId;
            vkCmdPushConstants(cmd, plDraw, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdBindIndexBuffer(cmd, vk.get_buffer(bI).buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, idxCnt, 1, 0, 0, 0);
        };

        drawItem(dsFloor, bFloorI, static_cast<uint32_t>(floorIdx.size()), mat4_identity(), 0, 0, 0u);
        drawItem(gHero.dsDrawBody, gHero.bIdx, static_cast<uint32_t>(hero.bodyIndices.size()), heroWorld, 1, hero.bodyHasEmi ? 1u : 0u, 0);
        if (hero.hasWeapon)
            drawItem(gHero.dsDrawWeap, gHero.bWIdx, static_cast<uint32_t>(hero.weaponIndices.size()), heroWeapWorld, 1, hero.weapHasEmi ? 1u : 0u, 0);
        drawItem(gBoss.dsDrawBody, gBoss.bIdx, static_cast<uint32_t>(boss.bodyIndices.size()), bossWorld, 1, boss.bodyHasEmi ? 1u : 0u, 0);
        if (boss.hasWeapon)
            drawItem(gBoss.dsDrawWeap, gBoss.bWIdx, static_cast<uint32_t>(boss.weaponIndices.size()), bossWeapWorld, 1, boss.weapHasEmi ? 1u : 0u, 0);

        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 2);
        W2_VK_OK(vkEndCommandBuffer(cmd));

        W2_VK_OK(vkResetFences(d, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        W2_VK_OK(vkQueueSubmit(vk.queue(), 1, &si, fence));
        W2_VK_OK(vkWaitForFences(d, 1, &fence, VK_TRUE, UINT64_MAX));

        uint64_t ts[3]{};
        W2_VK_OK(vkGetQueryPoolResults(d, qp, 0, 3, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double sc = static_cast<double>(vk.caps().timestamp_period_ns) * 1e-6;
        outSkinMs = (ts[1] - ts[0]) * sc;
        outDrawMs = (ts[2] - ts[1]) * sc;
        outTotMs  = (ts[2] - ts[0]) * sc;
    };

    std::vector<double> tSkin, tDraw, tTot;
    const uint32_t warmup = 10, samples = 120;
    for (uint32_t i = 0; i < warmup + samples; ++i) {
        double msS = 0, msD = 0, msT = 0;
        runOneFrame(msS, msD, msT);
        if (i >= warmup) { tSkin.push_back(msS); tDraw.push_back(msD); tTot.push_back(msT); }
    }

    // 3x Repeat Render Bit-Identity Check
    std::vector<uint8_t> rgba(static_cast<size_t>(W) * H * 4);
    std::string sha[3];
    for (int r = 0; r < 3; ++r) {
        double a, b, c;
        runOneFrame(a, b, c);
        vk.readback_texture(tColor, rgba.data(), rgba.size(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        sha[r] = compute_sha256_hex(rgba.data(), rgba.size());
    }
    bool renderBitIdentical = (sha[0] == sha[1] && sha[1] == sha[2]);
    GpuCullStats st{};
    vk.readback_buffer(bStats, &st, sizeof(st));
    write_png_rgba8((outDir / "gpu_skinned_32bone_hero_boss.png").string(), W, H, rgba.data());

    double medSkin = percentile(tSkin, 0.5), medDraw = percentile(tDraw, 0.5), medTot = percentile(tTot, 0.5);
    double p99Tot = percentile(tTot, 0.99);
    bool p007Ok = (hero.rig.boneCount() == 32 && boss.rig.boneCount() == 32 &&
                   hero.helperBoneVertCount > 0 && boss.helperBoneVertCount > 0 &&
                   heroPosErr < 1e-4 && hero135PosErr < 1e-4 && bossPosErr < 1e-4 &&
                   heroHelperErr < 1e-4 && bossHelperErr < 1e-4 &&
                   heroHelperMove > 0.01 && bossHelperMove > 0.01 &&
                   renderBitIdentical && st.nan_inf_count == 0);
    std::printf("  [P0-07 Render 1080p n=%u] skin_dqs=%.4fms, pbr_draw=%.4fms, total_med=%.4fms (p99=%.4fms), NaN=%u, 3xBitId=%d -> %s\n",
                samples, medSkin, medDraw, medTot, p99Tot, st.nan_inf_count, renderBitIdentical, p007Ok ? "PASS" : "FAIL");

    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\"passed\":" << (p007Ok ? "true" : "false")
       << ",\"resolution\":\"1920x1080\",\"samples\":" << samples
       << ",\"hero\":{\"bones\":" << hero.rig.boneCount()
       << ",\"verts\":" << hero.bodyBindVerts.size()
       << ",\"tris\":" << (hero.bodyIndices.size() / 3)
       << ",\"helper_bone_verts_ge26\":" << hero.helperBoneVertCount
       << ",\"combat_max_pos_err_m\":" << heroPosErr
       << ",\"combat_max_nrm_err\":" << heroNrmErr
       << ",\"combat_helper_max_pos_err_m\":" << heroHelperErr
       << ",\"combat_helper_max_moved_m\":" << heroHelperMove
       << ",\"pose135_max_pos_err_m\":" << hero135PosErr
       << ",\"pose135_helper_max_pos_err_m\":" << hero135HelperErr << "}"
       << ",\"boss\":{\"bones\":" << boss.rig.boneCount()
       << ",\"verts\":" << boss.bodyBindVerts.size()
       << ",\"tris\":" << (boss.bodyIndices.size() / 3)
       << ",\"helper_bone_verts_ge26\":" << boss.helperBoneVertCount
       << ",\"cleave_max_pos_err_m\":" << bossPosErr
       << ",\"cleave_max_nrm_err\":" << bossNrmErr
       << ",\"cleave_helper_max_pos_err_m\":" << bossHelperErr
       << ",\"cleave_helper_max_moved_m\":" << bossHelperMove << "}"
       << ",\"gpu_timing_ms\":{\"skin_dqs_comp_median\":" << medSkin
       << ",\"skinned_pbr_draw_median\":" << medDraw
       << ",\"total_median\":" << medTot
       << ",\"total_p99\":" << p99Tot << "}"
       << ",\"nan_inf_count\":" << st.nan_inf_count
       << ",\"repeat_3x_bit_identical\":" << (renderBitIdentical ? "true" : "false")
       << ",\"frame_sha256\":\"" << sha[0] << "\"}";
    res.p0_07_passed = p007Ok;
    res.p0_07_json = js.str();

    // Clean up Vulkan handles
    vkDestroyFence(d, fence, nullptr);
    vkFreeCommandBuffers(d, vk.cmd_pool(), 1, &cmd);
    vkDestroyQueryPool(d, qp, nullptr);
    vkDestroyPipeline(d, pipeDraw, nullptr); vkDestroyPipelineLayout(d, plDraw, nullptr); vkDestroyDescriptorSetLayout(d, dslDraw, nullptr);
    vkDestroyPipeline(d, pipeSkin, nullptr); vkDestroyPipelineLayout(d, plSkin, nullptr); vkDestroyDescriptorSetLayout(d, dslSkin, nullptr);
    vkDestroyDescriptorPool(d, pool, nullptr);
    vkDestroyFramebuffer(d, fb, nullptr);
    vkDestroyRenderPass(d, rp, nullptr);

    auto freeChar = [&](GpuChar& gc, const LoadedGlbCharacter& ch) {
        vk.destroy_buffer(gc.bBind); vk.destroy_buffer(gc.bDQ); vk.destroy_buffer(gc.bOut); vk.destroy_buffer(gc.bIdx);
        vk.destroy_texture(gc.tAlb); vk.destroy_texture(gc.tNrm); vk.destroy_texture(gc.tOrm);
        if (ch.bodyHasEmi) vk.destroy_texture(gc.tEmi);
        if (ch.hasWeapon) {
            vk.destroy_buffer(gc.bWVert); vk.destroy_buffer(gc.bWIdx);
            vk.destroy_texture(gc.tWAlb); vk.destroy_texture(gc.tWNrm); vk.destroy_texture(gc.tWOrm);
            if (ch.weapHasEmi) vk.destroy_texture(gc.tWEmi);
        }
    };
    freeChar(gHero, hero); freeChar(gBoss, boss);
    vk.destroy_texture(tDummy); vk.destroy_texture(tColor); vk.destroy_texture(tDepth);
    vk.destroy_buffer(bFloorV); vk.destroy_buffer(bFloorI);
    vk.destroy_buffer(bLights); vk.destroy_buffer(bUbo); vk.destroy_buffer(bStats);
    return res;
}

} // namespace ae::w2
