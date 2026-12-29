#pragma once

#include "ae/world/spatial_index.hpp"
#include "ae/world/world_gen.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::world {

// 4096-byte page-aligned binary .aepak v5 container (P1-07: 0% XorShift fill, 100% real game payloads!)
inline constexpr uint32_t kAepakPageAlign = 4096;
inline constexpr uint32_t kAepakVersion = 5;
inline constexpr uint32_t kZoneChunkVersion = 2;

// Real 3D Terrain / Prop Mesh Vertex (32 bytes, packed LE)
struct PackedVertex {
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    float u = 0.0f, v = 0.0f;
};
static_assert(sizeof(PackedVertex) == 32);

// Real Prop / Terrain Collider Record (AABB + OBB, 80 bytes)
struct PropCollider {
    uint32_t entityId = 0;
    uint8_t kind = 0;
    uint8_t floorLayer = 0;
    uint16_t flags = 0;
    float aabbMinX = 0.0f, aabbMinY = 0.0f, aabbMinZ = 0.0f;
    float aabbMaxX = 0.0f, aabbMaxY = 0.0f, aabbMaxZ = 0.0f;
    float obbCenterX = 0.0f, obbCenterY = 0.0f, obbCenterZ = 0.0f;
    float obbHalfX = 0.0f, obbHalfY = 0.0f, obbHalfZ = 0.0f;
    float yawCos = 1.0f, yawSin = 0.0f;
    float radius = 0.0f, height = 0.0f;
};
static_assert(sizeof(PropCollider) == 72);

// Flat Binary BVH Node over zone colliders (32 bytes)
struct BvhNode {
    float minX = 0.0f, minY = 0.0f, minZ = 0.0f;
    float maxX = 0.0f, maxY = 0.0f, maxZ = 0.0f;
    int32_t leftOrFirst = -1; // >= 0: left child index if count == 0, else first collider index
    int32_t rightOrCount = 0; // if count > 0: leaf collider count; if <= 0: -(right child index) - 1
};
static_assert(sizeof(BvhNode) == 32);

// Real Navigation Mesh Vertex (12 bytes) & Convex Quad Polygon (48 bytes)
struct NavVertex {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};
static_assert(sizeof(NavVertex) == 12);

struct NavPoly {
    uint32_t verts[4]{};       // indices into navVertices
    int32_t neighbors[4]{-1, -1, -1, -1}; // adjacent navPoly indices (-1 = wall/border)
    float centerX = 0.0f, centerY = 0.0f, centerZ = 0.0f;
    float area = 0.0f;
};
static_assert(sizeof(NavPoly) == 48);

// Packed Zone Portal (20 bytes)
struct PackedPortal {
    uint16_t targetZoneId = 0;
    uint16_t reserved = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float rampSlopeDeg = 0.0f;
};
static_assert(sizeof(PackedPortal) == 20);

// Per-Zone Binary Chunk Sub-Header ("AEZN0002", 128 bytes)
struct ZoneChunkHeader {
    char magic[8] = {'A', 'E', 'Z', 'N', '0', '0', '0', '2'};
    uint32_t version = kZoneChunkVersion;
    uint16_t zoneId = 0;
    uint8_t archetype = 0;
    uint8_t hasApex = 0;
    int32_t gx = 0;
    int32_t gz = 0;
    uint64_t zoneSeed = 0;
    float originX = 0.0f;
    float originZ = 0.0f;
    float sizeM = 100.0f;
    uint32_t terrainGridRes = 0;      // e.g. 161 (161x161 vertices)
    uint32_t navGridRes = 0;          // e.g. 48 (48x48 nav cells)
    uint32_t terrainVertexCount = 0;
    uint32_t terrainIndexCount = 0;
    uint32_t propVertexCount = 0;
    uint32_t propIndexCount = 0;
    uint32_t colliderCount = 0;
    uint32_t bvhNodeCount = 0;
    uint32_t navVertexCount = 0;
    uint32_t navPolyCount = 0;
    uint32_t entityCount = 0;
    uint32_t portalCount = 0;
    uint32_t coarseGridRes = 0;       // 25x25 coarse walkable height grid
    uint32_t payloadByteSize = 0;     // exact real payload bytes (excluding 4096B tail zero-pad)
    uint32_t reserved[7]{};           // Explicit zeroed reserved words through offset 128 (0 tail padding!)
};
static_assert(sizeof(ZoneChunkHeader) == 128);
static_assert(offsetof(ZoneChunkHeader, reserved) == 100);
static_assert(offsetof(ZoneChunkHeader, reserved) + sizeof(ZoneChunkHeader::reserved) == sizeof(ZoneChunkHeader),
              "ZoneChunkHeader must have ZERO uninitialized tail padding (P1-07)");
static_assert(sizeof(WorldEntity) == 32);

struct AepakZoneTocEntry {
    uint16_t zoneId = 0;
    uint8_t archetype = 0;
    uint8_t hasApex = 0;
    uint32_t entityCount = 0;
    uint64_t fileOffset = 0;      // 4096-byte aligned
    uint64_t diskBytes = 0;       // 4096-byte aligned disk span
    uint64_t realPayloadBytes = 0; // exact structured payload bytes (0% XorShift!)
    uint64_t payloadChecksum = 0;  // FNV-1a 64-bit over every byte of diskBytes
};
static_assert(sizeof(AepakZoneTocEntry) == 40);
static_assert(offsetof(AepakZoneTocEntry, payloadChecksum) + sizeof(uint64_t) == sizeof(AepakZoneTocEntry));

struct AepakHeader {
    char magic[8] = {'A', 'E', 'P', 'A', 'K', '0', '0', '5'};
    uint32_t version = kAepakVersion;
    uint32_t zoneCount = 0;
    uint32_t gridN = 10;
    float zoneSizeM = 100.0f;
    uint64_t worldSeed = 0;
    uint64_t totalFileBytes = 0;
    uint64_t tocOffset = 0;
};
static_assert(sizeof(AepakHeader) == 48);
static_assert(offsetof(AepakHeader, tocOffset) + sizeof(uint64_t) == sizeof(AepakHeader));

struct AepakBuildReport {
    bool ok = false;
    std::string path;
    uint32_t zoneCount = 0;
    uint64_t totalFileBytes = 0;
    double totalMiB = 0.0;
    double writeSec = 0.0;
    double writeBandwidthMBs = 0.0;
    std::string tocHash;

    // P1-07 Transparent Payload Accounting (0% XorShift fill!)
    uint64_t headerAndTocBytes = 0;
    uint64_t terrainMeshBytes = 0;
    uint64_t propMeshBytes = 0;
    uint64_t colliderBvhBytes = 0;
    uint64_t navMeshBytes = 0;
    uint64_t entityPortalBytes = 0;
    uint64_t alignmentPaddingBytes = 0;
    uint64_t xorshiftFillBytes = 0; // Strictly 0!
    double realPayloadPct = 0.0;
};

// Decoded runtime zone produced strictly from disk bytes (NO pre-built world.allEntities!)
struct DecodedZonePayload {
    uint16_t zoneId = 0;
    int gx = 0;
    int gz = 0;
    ZoneArchetype archetype = ZoneArchetype::OutdoorArena;
    bool hasApex = false;
    uint64_t zoneSeed = 0;
    float originX = 0.0f;
    float originZ = 0.0f;
    float sizeM = 100.0f;
    float centerX = 50.0f;
    float centerZ = 50.0f;
    uint32_t terrainGridRes = 0;
    uint32_t navGridRes = 0;

    std::vector<PackedVertex> terrainVertices;
    std::vector<uint32_t> terrainIndices;
    std::vector<PackedVertex> propVertices;
    std::vector<uint32_t> propIndices;
    std::vector<PropCollider> colliders;
    std::vector<BvhNode> bvhNodes;
    std::vector<NavVertex> navVertices;
    std::vector<NavPoly> navPolys;
    std::vector<WorldEntity> entities;
    std::vector<PackedPortal> portals;

    // Live per-zone spatial index built directly from decoded disk entities!
    SpatialHash spatialHash{20.0f};

    // Actual decoded runtime footprint in bytes (honest accounting, no synthetic multiplier)
    uint64_t actualDecodedBytes() const;

    bool hasValidTerrainGrid() const noexcept {
        return std::isfinite(sizeM) && sizeM > 0.0f && terrainGridRes >= 2u &&
               terrainVertices.size() == static_cast<uint64_t>(terrainGridRes) * static_cast<uint64_t>(terrainGridRes);
    }

    // Runtime queries directly against disk-decoded geometry/colliders/navmesh:
    bool trySampleTerrainHeightWorld(float wx, float wz, float& outHeight) const noexcept;
    float sampleTerrainHeightWorld(float wx, float wz) const;
    float queryNearestColliderDist2D(float wx, float wz, uint32_t& outEntityId) const;
    // Exact containment query over walkable nav polygons; returns -1 on miss (outside zone or unwalkable hole).
    int32_t findNavPolyAtWorld(float wx, float wz) const;
    // Explicit nearest walkable nav polygon projection (returns -1 only if navPolys is empty).
    int32_t findNearestNavPolyAtWorld(float wx, float wz, float* outDistSq = nullptr) const;
};

// Build a 100% real-payload .aepak v5 file on NVMe (0 bytes XorShift fill!)
AepakBuildReport buildAepakFile(const GeneratedWorld& world,
                                const std::string& outPath,
                                uint32_t terrainGridRes = 161,
                                uint32_t navGridRes = 48);

// Read and validate the .aepak v5 header + TOC from disk.
// When requireFullFileSize is true, also verifies every chunk's disk span fits inside actual on-disk file size.
bool readAepakIndex(const std::string& path,
                    AepakHeader& outHeader,
                    std::vector<AepakZoneTocEntry>& outToc,
                    std::string& err,
                    bool requireFullFileSize = false);

// Decode and structurally validate a raw chunk buffer into DecodedZonePayload (Gate 3 of P0-09!)
bool decodeZoneChunk(const uint8_t* raw,
                     size_t rawSize,
                     uint16_t expectedZoneId,
                     uint32_t expectedEntityCount,
                     DecodedZonePayload& outDecoded,
                     std::string& err);

} // namespace ae::world
