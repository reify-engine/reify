#pragma once

#include "ae/world/common.hpp"

#include <string>
#include <vector>

namespace ae::world {

enum class ZoneArchetype : uint8_t {
    Dungeon = 0,       // Multi-layer subterranean chambers, ramps, pillars
    Terraced = 1,      // Multi-tier terraced courtyards, elevated decks, towers
    OutdoorArena = 2   // Eroded heightfield basin, plateaus, vertical landmarks
};

const char* zoneArchetypeName(ZoneArchetype a);

enum class EntityKind : uint8_t {
    PropPillar = 0,
    PropBoulder = 1,
    PropCrate = 2,
    ColliderWall = 3,
    SpawnPlayer = 4,
    SpawnMob = 5,
    SpawnElite = 6,
    SpawnApex = 7
};

struct WorldEntity {
    uint32_t id = 0;
    uint16_t zoneId = 0;
    uint8_t floorLayer = 0; // 0 = ground, 1 = elevated upper deck
    EntityKind kind = EntityKind::PropPillar;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 0.8f;
    float height = 2.0f;
    float yaw = 0.0f;
};

struct ZonePortal {
    uint16_t targetZoneId = 0;
    Vec3 entryPos{};
    float rampSlopeDeg = 0.0f;
};

struct ZoneData {
    uint16_t zoneId = 0;
    int gx = 0;
    int gz = 0;
    ZoneArchetype archetype = ZoneArchetype::OutdoorArena;
    uint64_t seed = 0;
    float originX = 0.0f;
    float originZ = 0.0f;
    float sizeM = 100.0f;
    float centerX = 50.0f;
    float centerZ = 50.0f;
    bool hasApex = false;
    bool hasUpperLayer = false;

    static constexpr int kGridRes = 25; // 25x25 heightfield grid (4.167m cell spacing -> 100m span)
    std::vector<float> heights;         // kGridRes * kGridRes
    std::vector<uint8_t> walkable;      // kGridRes * kGridRes (1 = walkable)
    std::vector<ZonePortal> portals;
    std::vector<WorldEntity> entities;

    bool hasValidHeightGrid() const noexcept {
        return std::isfinite(sizeM) && sizeM > 0.0f &&
               heights.size() == static_cast<size_t>(kGridRes) * static_cast<size_t>(kGridRes);
    }
    bool trySampleHeightLocal(float lx, float lz, float& outHeight) const noexcept;
    float sampleHeightLocal(float lx, float lz) const;
};

struct WorldGenConfig {
    uint64_t worldSeed = 20261227ULL;
    int gridN = 10;                  // 10x10 = 100 zones
    float zoneSizeM = 100.0f;        // 100m x 100m per zone -> 1000m x 1000m world
    float agentRadius = 0.5f;
    float maxWalkableSlopeDeg = 32.0f;
    int targetEntitiesPerZone = 128; // 100 * 128 = 12,800 entities (>= 10,000!)
};

struct WorldTopologyQaReport {
    bool passed = false;
    bool configValid = true;
    bool referenceScale10kPassed = false;
    std::string error;
    int totalZones = 0;
    int reachableZones = 0;
    double zoneConnectivityPct = 0.0;

    int totalEntities = 0;
    int totalPropsAndColliders = 0;
    int totalSpawnNodes = 0;
    int reachableSpawnNodes = 0;
    int spawnDeadlocks = 0;
    int propPlacementShortfalls = 0;
    int spawnPlacementShortfalls = 0;

    int walkableCells = 0;
    int slopeViolations = 0;
    float maxObservedWalkableSlopeDeg = 0.0f;

    int cameraRaysTested = 0;
    int topDownOccludedRays = 0;
    int orbitOccludedRays = 0;
    double topDownOcclusionPct = 0.0; // must be < 3.0%
    double orbitOcclusionPct = 0.0;   // must be < 3.0%

    double generationMs = 0.0;
    std::string topologyHash;
};

struct GeneratedWorld {
    WorldGenConfig config;
    std::vector<ZoneData> zones;
    std::vector<WorldEntity> allEntities; // flat index of all 10,000+ entities
    WorldTopologyQaReport qa;
};

// Deterministically compile a 100-zone multi-layer 3D world from a single seed & run full automated topology + 3D camera QA.
GeneratedWorld generateAndVerifyWorld100(const WorldGenConfig& cfg = WorldGenConfig{});

} // namespace ae::world
