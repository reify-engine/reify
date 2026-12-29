#include "ae/geo/glb_export.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

#ifdef AE_HAS_FASTGLTF
#include <fastgltf/core.hpp>
#include <fastgltf/types.hpp>
#endif

namespace ae::geo {

namespace {

size_t appendPadded4(std::vector<uint8_t>& bin, const void* data, size_t nBytes) {
    size_t off = bin.size();
    const auto* p = static_cast<const uint8_t*>(data);
    bin.insert(bin.end(), p, p + nBytes);
    while ((bin.size() % 4) != 0) bin.push_back(0);
    return off;
}

bool writeGlbFile(const std::string& path, const std::string& jsonIn, const std::vector<uint8_t>& bin,
                  std::string* outSha256 = nullptr, size_t* outBytes = nullptr) {
    std::string js = jsonIn;
    while ((js.size() % 4) != 0) js.push_back(' ');

    uint32_t totalLen = 12u + 8u + static_cast<uint32_t>(js.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> fileBuf;
    fileBuf.reserve(totalLen);
    auto pushU32 = [&](uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        fileBuf.insert(fileBuf.end(), p, p + 4);
    };
    pushU32(0x46546C67u); // "glTF"
    pushU32(2u);
    pushU32(totalLen);
    pushU32(static_cast<uint32_t>(js.size()));
    pushU32(0x4E4F534Au); // "JSON"
    fileBuf.insert(fileBuf.end(), js.begin(), js.end());
    pushU32(static_cast<uint32_t>(bin.size()));
    pushU32(0x004E4942u); // "BIN\0"
    fileBuf.insert(fileBuf.end(), bin.begin(), bin.end());

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(fileBuf.data()), static_cast<std::streamsize>(fileBuf.size()));
    if (!out) return false;

    if (outBytes) *outBytes = fileBuf.size();
    if (outSha256) *outSha256 = sha256Hex(fileBuf.data(), fileBuf.size());
    return true;
}

} // namespace

GlbExportResult exportPbrGlb(
    const std::string& path,
    const std::string& assetName,
    const UvMesh& uvMesh,
    const PbrTextureSet& pbr,
    const RiggedCharacter* rig,
    const UvMesh* attachUv,
    const PbrTextureSet* attachPbr) {

    GlbExportResult res;
    std::vector<uint8_t> bin;

    struct BufView { size_t off; size_t len; int target; };
    struct Acc { int bv; int compType; size_t count; std::string type; bool norm; bool hasMinMax; Vec3 mn; Vec3 mx; };
    std::vector<BufView> bvs;
    std::vector<Acc> accs;

    auto addBV = [&](const void* data, size_t len, int target) -> int {
        size_t off = appendPadded4(bin, data, len);
        int id = static_cast<int>(bvs.size());
        bvs.push_back({off, len, target});
        return id;
    };
    auto addAcc = [&](int bv, int comp, size_t cnt, const std::string& type, bool norm = false,
                      bool hasMM = false, Vec3 mn = {}, Vec3 mx = {}) -> int {
        int id = static_cast<int>(accs.size());
        accs.push_back({bv, comp, cnt, type, norm, hasMM, mn, mx});
        return id;
    };

    const bool hasRig = (rig != nullptr && !rig->bones.empty() &&
                         rig->skin.joints.size() == rig->bodyMesh.vertCount() &&
                         rig->skin.weights.size() == rig->bodyMesh.vertCount());
    const uint32_t nV = uvMesh.vertCount();
    const bool hasAttach = (attachUv != nullptr && attachUv->vertCount() > 0 && attachPbr != nullptr);
    if (hasRig && hasAttach) {
        if (rig->attachSocketIdx < 0 || static_cast<size_t>(rig->attachSocketIdx) >= rig->sockets.size()) {
            res.ok = false;
            res.error = "Attachment socket index out of bounds (" + std::to_string(rig->attachSocketIdx) +
                        ", sockets=" + std::to_string(rig->sockets.size()) + ")";
            return res;
        }
    }

    // Body vertex buffers
    Vec3 pMin{1e30f,1e30f,1e30f}, pMax{-1e30f,-1e30f,-1e30f};
    for (const auto& p : uvMesh.positions) { pMin = vmin(pMin, p); pMax = vmax(pMax, p); }

    int bvPos = addBV(uvMesh.positions.data(), nV * sizeof(Vec3), 34962);
    int bvNrm = addBV(uvMesh.normals.data(),   nV * sizeof(Vec3), 34962);
    int bvTan = addBV(uvMesh.tangents.data(),  nV * sizeof(Vec4), 34962);
    int bvUv  = addBV(uvMesh.uvs.data(),       nV * sizeof(Vec2), 34962);
    int bvIdx = addBV(uvMesh.indices.data(),   uvMesh.indices.size() * sizeof(uint32_t), 34963);

    int accPos = addAcc(bvPos, 5126, nV, "VEC3", false, true, pMin, pMax);
    int accNrm = addAcc(bvNrm, 5126, nV, "VEC3");
    int accTan = addAcc(bvTan, 5126, nV, "VEC4");
    int accUv  = addAcc(bvUv,  5126, nV, "VEC2");
    int accIdx = addAcc(bvIdx, 5125, uvMesh.indices.size(), "SCALAR");

    int accJnt = -1, accWgt = -1, accIbm = -1;
    if (hasRig) {
        std::vector<uint16_t> jntBuf(nV * 4, 0);
        std::vector<uint16_t> wgtBuf(nV * 4, 0);
        for (uint32_t i = 0; i < nV; ++i) {
            uint32_t pid = (i < uvMesh.posIds.size()) ? uvMesh.posIds[i] : i;
            if (pid >= rig->skin.joints.size() || pid >= rig->skin.weights.size()) {
                res.ok = false;
                res.error = "UV mesh posId out of skin bounds at vertex " + std::to_string(i);
                return res;
            }
            int left = 65535;
            int lastNZ = 0;
            for (int k = 0; k < 4; ++k) {
                jntBuf[4*i + k] = rig->skin.joints[pid][k];
                uint8_t w8 = rig->skin.weights[pid][k];
                int w16 = (k == 3) ? left : std::min(left, static_cast<int>(std::lround((w8 / 255.0) * 65535.0)));
                wgtBuf[4*i + k] = static_cast<uint16_t>(std::clamp(w16, 0, 65535));
                left -= wgtBuf[4*i + k];
                if (wgtBuf[4*i + k] > 0) lastNZ = k;
            }
            if (left != 0) wgtBuf[4*i + lastNZ] = static_cast<uint16_t>(std::clamp(static_cast<int>(wgtBuf[4*i + lastNZ]) + left, 0, 65535));
        }
        int bvJnt = addBV(jntBuf.data(), jntBuf.size() * sizeof(uint16_t), 34962);
        int bvWgt = addBV(wgtBuf.data(), wgtBuf.size() * sizeof(uint16_t), 34962);
        accJnt = addAcc(bvJnt, 5123, nV, "VEC4", false);
        accWgt = addAcc(bvWgt, 5123, nV, "VEC4", true); // UNORM16 sum == 65535 (W1E s6.2!)

        // Column-major FLOAT MAT4 inverseBindMatrices (bind rotation = identity -> translation = -bindWorldPos)
        std::vector<float> ibms(rig->bones.size() * 16, 0.0f);
        for (size_t b = 0; b < rig->bones.size(); ++b) {
            float* m = &ibms[b * 16];
            m[0] = 1.0f; m[5] = 1.0f; m[10] = 1.0f; m[15] = 1.0f;
            m[12] = -rig->bones[b].bindWorldPos.x;
            m[13] = -rig->bones[b].bindWorldPos.y;
            m[14] = -rig->bones[b].bindWorldPos.z;
        }
        int bvIbm = addBV(ibms.data(), ibms.size() * sizeof(float), 0);
        accIbm = addAcc(bvIbm, 5126, rig->bones.size(), "MAT4");
    }

    // Optional attachment primitive (rigidly attached to socket node if rigged, or root node if unrigged)
    int wAccPos=-1, wAccNrm=-1, wAccTan=-1, wAccUv=-1, wAccIdx=-1;
    if (hasAttach) {
        Vec3 wMin{1e30f,1e30f,1e30f}, wMax{-1e30f,-1e30f,-1e30f};
        for (const auto& p : attachUv->positions) { wMin = vmin(wMin, p); wMax = vmax(wMax, p); }
        uint32_t wnV = attachUv->vertCount();
        wAccPos = addAcc(addBV(attachUv->positions.data(), wnV * sizeof(Vec3), 34962), 5126, wnV, "VEC3", false, true, wMin, wMax);
        wAccNrm = addAcc(addBV(attachUv->normals.data(),   wnV * sizeof(Vec3), 34962), 5126, wnV, "VEC3");
        wAccTan = addAcc(addBV(attachUv->tangents.data(),  wnV * sizeof(Vec4), 34962), 5126, wnV, "VEC4");
        wAccUv  = addAcc(addBV(attachUv->uvs.data(),       wnV * sizeof(Vec2), 34962), 5126, wnV, "VEC2");
        wAccIdx = addAcc(addBV(attachUv->indices.data(),   attachUv->indices.size() * sizeof(uint32_t), 34963), 5125, attachUv->indices.size(), "SCALAR");
    }

    // Embed 2K PBR PNG images into BIN chunk
    std::vector<int> imgBVs;
    auto embedImg = [&](const std::vector<uint8_t>& rgb, int w, int h) -> int {
        auto png = encodePngRgb8(rgb.data(), w, h);
        int bv = addBV(png.data(), png.size(), 0);
        int imgId = static_cast<int>(imgBVs.size());
        imgBVs.push_back(bv);
        return imgId;
    };

    int imgAlb = embedImg(pbr.albedo, pbr.width, pbr.height);
    int imgNrm = embedImg(pbr.normal, pbr.width, pbr.height);
    int imgOrm = embedImg(pbr.orm,    pbr.width, pbr.height);
    int imgEm  = pbr.hasEmissive ? embedImg(pbr.emissive, pbr.width, pbr.height) : -1;

    int wImgAlb = -1, wImgNrm = -1, wImgOrm = -1, wImgEm = -1;
    if (hasAttach) {
        wImgAlb = embedImg(attachPbr->albedo, attachPbr->width, attachPbr->height);
        wImgNrm = embedImg(attachPbr->normal, attachPbr->width, attachPbr->height);
        wImgOrm = embedImg(attachPbr->orm,    attachPbr->width, attachPbr->height);
        if (attachPbr->hasEmissive) wImgEm = embedImg(attachPbr->emissive, attachPbr->width, attachPbr->height);
    }

    // Build glTF 2.0 JSON
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"ae-det-e3-proc-geo-cpp23\"},";
    js << "\"scene\":0,\"scenes\":[{\"nodes\":[0";
    if (hasRig) js << ",1"; // node 1 = root bone
    else if (hasAttach) js << ",1"; // node 1 = unrigged attachment root node
    js << "]}],";

    // Nodes: node 0 = body mesh; if rigged: nodes 1..nb = bones (+ socket child if attach); else if attach: node 1 = attach
    js << "\"nodes\":[";
    js << "{\"name\":\"" << assetName << "\",\"mesh\":0" << (hasRig ? ",\"skin\":0" : "") << "}";
    int attachNodeIdx = -1;
    if (hasRig) {
        const size_t nb = rig->bones.size();
        if (hasAttach) attachNodeIdx = static_cast<int>(1 + nb);
        std::vector<std::vector<int>> children(nb);
        for (size_t b = 0; b < nb; ++b) {
            if (rig->bones[b].parent >= 0) children[rig->bones[b].parent].push_back(static_cast<int>(1 + b));
        }
        if (hasAttach) {
            int pb = rig->sockets[static_cast<size_t>(rig->attachSocketIdx)].parentBone;
            if (pb >= 0 && pb < static_cast<int>(nb)) children[pb].push_back(attachNodeIdx);
        }
        for (size_t b = 0; b < nb; ++b) {
            const auto& bn = rig->bones[b];
            js << ",{\"name\":\"" << bn.name << "\",\"translation\":["
               << bn.localOffset.x << "," << bn.localOffset.y << "," << bn.localOffset.z << "]";
            if (!children[b].empty()) {
                js << ",\"children\":[";
                for (size_t c = 0; c < children[b].size(); ++c) {
                    if (c) js << ",";
                    js << children[b][c];
                }
                js << "]";
            }
            js << "}";
        }
        if (hasAttach) {
            const auto& sk = rig->sockets[static_cast<size_t>(rig->attachSocketIdx)];
            const std::string sockName = sk.name.empty() ? "attach_socket" : ("attach_" + sk.name);
            js << ",{\"name\":\"" << sockName << "\",\"mesh\":1,\"translation\":["
               << sk.localTransform.pos.x << "," << sk.localTransform.pos.y << "," << sk.localTransform.pos.z
               << "],\"rotation\":["
               << sk.localTransform.rot.x << "," << sk.localTransform.rot.y << ","
               << sk.localTransform.rot.z << "," << sk.localTransform.rot.w << "]}";
        }
    } else if (hasAttach) {
        js << ",{\"name\":\"" << assetName << "_attach\",\"mesh\":1}";
    }
    js << "],";

    if (hasRig) {
        js << "\"skins\":[{\"name\":\"" << assetName << "_skin\",\"inverseBindMatrices\":" << accIbm
           << ",\"skeleton\":1,\"joints\":[";
        for (size_t b = 0; b < rig->bones.size(); ++b) {
            if (b) js << ",";
            js << (1 + b);
        }
        js << "]}],";
    }

    // Meshes
    js << "\"meshes\":[{\"name\":\"" << assetName << "_mesh\",\"primitives\":[{\"attributes\":{"
       << "\"POSITION\":" << accPos << ",\"NORMAL\":" << accNrm
       << ",\"TANGENT\":" << accTan << ",\"TEXCOORD_0\":" << accUv;
    if (hasRig) js << ",\"JOINTS_0\":" << accJnt << ",\"WEIGHTS_0\":" << accWgt;
    js << "},\"indices\":" << accIdx << ",\"material\":0,\"extras\":{\"ae\":{\"partId\":0,\"materialSlot\":0,\"closed\":true}}}]}";
    if (hasAttach) {
        js << ",{\"name\":\"" << assetName << "_attach\",\"primitives\":[{\"attributes\":{"
           << "\"POSITION\":" << wAccPos << ",\"NORMAL\":" << wAccNrm
           << ",\"TANGENT\":" << wAccTan << ",\"TEXCOORD_0\":" << wAccUv
           << "},\"indices\":" << wAccIdx << ",\"material\":1,\"extras\":{\"ae\":{\"partId\":1,\"materialSlot\":1,\"closed\":true}}}]}";
    }
    js << "],";

    // Materials
    js << "\"materials\":[{\"name\":\"" << assetName << "_pbr\",\"pbrMetallicRoughness\":{"
       << "\"baseColorTexture\":{\"index\":" << imgAlb << "},"
       << "\"metallicRoughnessTexture\":{\"index\":" << imgOrm << "},"
       << "\"metallicFactor\":1.0,\"roughnessFactor\":1.0},"
       << "\"normalTexture\":{\"index\":" << imgNrm << "},"
       << "\"occlusionTexture\":{\"index\":" << imgOrm << "}";
    if (imgEm >= 0) js << ",\"emissiveTexture\":{\"index\":" << imgEm << "},\"emissiveFactor\":[1.0,1.0,1.0]";
    js << "}";
    if (hasAttach) {
        js << ",{\"name\":\"" << assetName << "_attach_pbr\",\"pbrMetallicRoughness\":{"
           << "\"baseColorTexture\":{\"index\":" << wImgAlb << "},"
           << "\"metallicRoughnessTexture\":{\"index\":" << wImgOrm << "},"
           << "\"metallicFactor\":1.0,\"roughnessFactor\":1.0},"
           << "\"normalTexture\":{\"index\":" << wImgNrm << "},"
           << "\"occlusionTexture\":{\"index\":" << wImgOrm << "}";
        if (wImgEm >= 0) js << ",\"emissiveTexture\":{\"index\":" << wImgEm << "},\"emissiveFactor\":[1.0,1.0,1.0]";
        js << "}";
    }
    js << "],";

    // Samplers, Images, Textures
    js << "\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":10497,\"wrapT\":10497}],";
    js << "\"images\":[";
    for (size_t i = 0; i < imgBVs.size(); ++i) {
        if (i) js << ",";
        js << "{\"bufferView\":" << imgBVs[i] << ",\"mimeType\":\"image/png\"}";
    }
    js << "],\"textures\":[";
    for (size_t i = 0; i < imgBVs.size(); ++i) {
        if (i) js << ",";
        js << "{\"sampler\":0,\"source\":" << i << "}";
    }
    js << "],";

    // Buffers, BufferViews, Accessors
    js << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],\"bufferViews\":[";
    for (size_t i = 0; i < bvs.size(); ++i) {
        if (i) js << ",";
        js << "{\"buffer\":0,\"byteOffset\":" << bvs[i].off << ",\"byteLength\":" << bvs[i].len;
        if (bvs[i].target != 0) js << ",\"target\":" << bvs[i].target;
        js << "}";
    }
    js << "],\"accessors\":[";
    for (size_t i = 0; i < accs.size(); ++i) {
        if (i) js << ",";
        const auto& a = accs[i];
        js << "{\"bufferView\":" << a.bv << ",\"componentType\":" << a.compType
           << ",\"count\":" << a.count << ",\"type\":\"" << a.type << "\"";
        if (a.norm) js << ",\"normalized\":true";
        if (a.hasMinMax) {
            js << ",\"min\":[" << a.mn.x << "," << a.mn.y << "," << a.mn.z << "]"
               << ",\"max\":[" << a.mx.x << "," << a.mx.y << "," << a.mx.z << "]";
        }
        js << "}";
    }
    js << "]}";

    res.ok = writeGlbFile(path, js.str(), bin, &res.sha256, &res.fileBytes);
    if (!res.ok) {
        res.error = "Failed to write GLB file: " + path;
        return res;
    }

#ifdef AE_HAS_FASTGLTF
    {
        fastgltf::Parser parser;
        auto data = fastgltf::GltfDataBuffer::FromPath(path);
        if (data.error() == fastgltf::Error::None) {
            auto asset = parser.loadGltfBinary(data.get(), std::filesystem::path(path).parent_path(), fastgltf::Options::None);
            if (asset.error() == fastgltf::Error::None && fastgltf::validate(asset.get()) == fastgltf::Error::None) {
                res.fastgltfValidated = true;
            }
        }
    }
#endif
    return res;
}

bool exportCharQaBundle(
    const std::string& glbPath,
    const std::string& rigJsonPath,
    const RiggedCharacter& rig20,
    bool excludeGripZone) {

    const uint32_t nV = rig20.bodyMesh.vertCount();
    const uint32_t nI = static_cast<uint32_t>(rig20.bodyMesh.indices.size());
    if (nV == 0 || nI == 0) return false;

    std::vector<uint8_t> colors(nV * 4, 255);
    std::vector<uint8_t> jnts(nV * 4, 0), wgts(nV * 4, 0);
    Vec3 pMin{1e30f,1e30f,1e30f}, pMax{-1e30f,-1e30f,-1e30f};
    for (uint32_t i = 0; i < nV; ++i) {
        pMin = vmin(pMin, rig20.bodyMesh.positions[i]);
        pMax = vmax(pMax, rig20.bodyMesh.positions[i]);
        colors[4*i+0] = 190; colors[4*i+1] = 195; colors[4*i+2] = 205; colors[4*i+3] = 255;
        for (int k = 0; k < 4; ++k) {
            jnts[4*i + k] = rig20.skin.joints[i][k];
            wgts[4*i + k] = rig20.skin.weights[i][k];
        }
    }

    std::vector<uint8_t> bin;
    size_t posOff = appendPadded4(bin, rig20.bodyMesh.positions.data(), nV * sizeof(Vec3));
    size_t nrmOff = appendPadded4(bin, rig20.bodyMesh.normals.data(),   nV * sizeof(Vec3));
    size_t colOff = appendPadded4(bin, colors.data(),                   colors.size());
    size_t jntOff = appendPadded4(bin, jnts.data(),                     jnts.size());
    size_t wgtOff = appendPadded4(bin, wgts.data(),                     wgts.size());
    size_t idxOff = appendPadded4(bin, rig20.bodyMesh.indices.data(),   nI * sizeof(uint32_t));

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"ae-det-e3-charqa\"},"
       << "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0,\"name\":\"" << rig20.name << "\"}],"
       << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"COLOR_0\":2,\"JOINTS_0\":3,\"WEIGHTS_0\":4},\"indices\":5}]}],"
       << "\"buffers\":[{\"byteLength\":" << bin.size() << "}],\"bufferViews\":["
       << "{\"buffer\":0,\"byteOffset\":" << posOff << ",\"byteLength\":" << (nV*12) << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << nrmOff << ",\"byteLength\":" << (nV*12) << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << colOff << ",\"byteLength\":" << (nV*4)  << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << jntOff << ",\"byteLength\":" << (nV*4)  << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << wgtOff << ",\"byteLength\":" << (nV*4)  << ",\"target\":34962},"
       << "{\"buffer\":0,\"byteOffset\":" << idxOff << ",\"byteLength\":" << (nI*4)  << ",\"target\":34963}"
       << "],\"accessors\":["
       << "{\"bufferView\":0,\"componentType\":5126,\"count\":" << nV << ",\"type\":\"VEC3\",\"min\":[" << pMin.x << "," << pMin.y << "," << pMin.z << "],\"max\":[" << pMax.x << "," << pMax.y << "," << pMax.z << "]},"
       << "{\"bufferView\":1,\"componentType\":5126,\"count\":" << nV << ",\"type\":\"VEC3\"},"
       << "{\"bufferView\":2,\"componentType\":5121,\"normalized\":true,\"count\":" << nV << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":3,\"componentType\":5121,\"count\":" << nV << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":4,\"componentType\":5121,\"normalized\":true,\"count\":" << nV << ",\"type\":\"VEC4\"},"
       << "{\"bufferView\":5,\"componentType\":5125,\"count\":" << nI << ",\"type\":\"SCALAR\"}"
       << "]}";

    if (!writeGlbFile(glbPath, js.str(), bin)) return false;

    // Write rig.json matching unmodified char_qa schema
    std::ostringstream rj;
    rj << std::fixed << std::setprecision(6);
    rj << "{\n  \"bones\": [\n";
    for (size_t i = 0; i < rig20.bones.size(); ++i) {
        const auto& b = rig20.bones[i];
        rj << "    {\"name\":\"" << b.name << "\",\"parent\":" << b.parent
           << ",\"bindWorldPos\":[" << b.bindWorldPos.x << "," << b.bindWorldPos.y << "," << b.bindWorldPos.z << "]}"
           << (i + 1 < rig20.bones.size() ? "," : "") << "\n";
    }
    rj << "  ],\n  \"sockets\": [\n";
    for (size_t i = 0; i < rig20.sockets.size(); ++i) {
        const auto& s = rig20.sockets[i];
        rj << "    {\"name\":\"" << s.name << "\",\"parentBone\":" << s.parentBone
           << ",\"pos\":[" << s.localTransform.pos.x << "," << s.localTransform.pos.y << "," << s.localTransform.pos.z << "]"
           << ",\"rot\":[" << s.localTransform.rot.x << "," << s.localTransform.rot.y << ","
           << s.localTransform.rot.z << "," << s.localTransform.rot.w << "]}"
           << (i + 1 < rig20.sockets.size() ? "," : "") << "\n";
    }
    rj << "  ],\n  \"parts\": [\n";
    rj << "    {\"name\":\"character_unified\",\"firstTri\":0,\"triCount\":" << rig20.bodyMesh.triCount()
       << ",\"expectClosed\":true,\"primaryBone\":0}\n  ]";

    if (rig20.socketLocalMesh.vertCount() > 0 && !rig20.socketLocalMesh.indices.empty()) {
        std::vector<uint32_t> wi;
        if (!excludeGripZone || rig20.gripExcludeRadius <= 1e-5f) {
            wi = rig20.socketLocalMesh.indices;
        } else {
            const auto& wv = rig20.socketLocalMesh.positions;
            const auto& srcI = rig20.socketLocalMesh.indices;
            for (size_t t = 0; t + 2 < srcI.size(); t += 3) {
                uint32_t a = srcI[t], b = srcI[t+1], c = srcI[t+2];
                if (length(wv[a]) > rig20.gripExcludeRadius &&
                    length(wv[b]) > rig20.gripExcludeRadius &&
                    length(wv[c]) > rig20.gripExcludeRadius) {
                    wi.push_back(a); wi.push_back(b); wi.push_back(c);
                }
            }
        }
        rj << ",\n  \"attachment\": {\n    \"socketIdx\":" << rig20.attachSocketIdx << ",\n    \"verts\":[";
        for (size_t i = 0; i < rig20.socketLocalMesh.vertCount(); ++i) {
            const auto& p = rig20.socketLocalMesh.positions[i];
            if (i) rj << ",";
            rj << "[" << p.x << "," << p.y << "," << p.z << "]";
        }
        rj << "],\n    \"indices\":[";
        for (size_t i = 0; i < wi.size(); ++i) {
            if (i) rj << ",";
            rj << wi[i];
        }
        rj << "]\n  }";
    }
    rj << "\n}\n";

    std::ofstream rout(rigJsonPath);
    if (!rout) return false;
    rout << rj.str();
    return (bool)rout;
}

} // namespace ae::geo
