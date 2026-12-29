#pragma once
// glTF 2.0 / GLB Binary Exporter (Embedded 2K PBR PNGs + Full Skin/IBM + Socket Attachments)
// + Unmodified char_qa Welded GLB & rig.json Exporter + fastgltf Round-Trip Validator

#include "ae/geo/rigging.hpp"
#include "ae/geo/uv_pbr.hpp"
#include <string>

namespace ae::geo {

struct GlbExportResult {
    bool ok = false;
    size_t fileBytes = 0;
    std::string sha256;
    bool fastgltfValidated = false;
    std::string error;
};

// Export complete production LOD0 GLB with UV-split render mesh, tangents, embedded 2K PBR PNG textures
// (Albedo sRGB, Tangent Normal, ORM [AO/Rough/Metal], Emissive), full Skin/IBM joints (if rigged),
// and socketed attachment primitive (if present).
GlbExportResult exportPbrGlb(
    const std::string& path,
    const std::string& assetName,
    const UvMesh& uvMesh,
    const PbrTextureSet& pbr,
    const RiggedCharacter* rig = nullptr,
    const UvMesh* attachUv = nullptr,
    const PbrTextureSet* attachPbr = nullptr);

// Export welded GLB + rig.json directly consumable by standard character QA tools
bool exportCharQaBundle(
    const std::string& glbPath,
    const std::string& rigJsonPath,
    const RiggedCharacter& rig20,
    bool excludeGripZone = true);

} // namespace ae::geo
