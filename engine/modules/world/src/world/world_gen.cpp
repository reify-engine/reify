#include "ae/world/world_gen.hpp"
#include "ae/core/det_math.hpp"

#include <chrono>
#include <cmath>
#include <queue>

namespace ae::world {

namespace {
inline float detTan(float x) noexcept {
    float s = 0.0f, c = 1.0f;
    ae::core::det_sincos(x, s, c);
    return (c == 0.0f) ? 0.0f : (s / c);
}
} // namespace

const char* zoneArchetypeName(ZoneArchetype a) {
    switch (a) {
        case ZoneArchetype::Dungeon:      return "dungeon";
        case ZoneArchetype::Terraced:     return "terraced";
        case ZoneArchetype::OutdoorArena: return "outdoor_arena";
    }
    return "unknown";
}

namespace {

inline float hash2D(int ix, int iz, uint64_t seed) {
    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(ix))) |
                 (static_cast<uint64_t>(static_cast<uint32_t>(iz)) << 32);
    SplitMix64 rng(k ^ seed ^ 0x9E3779B97F4A7C15ULL);
    return rng.nextFloat01();
}

float valueNoise2D(float x, float z, uint64_t seed) {
    int ix = static_cast<int>(std::floor(x));
    int iz = static_cast<int>(std::floor(z));
    float fx = x - static_cast<float>(ix);
    float fz = z - static_cast<float>(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    float a = hash2D(ix, iz, seed);
    float b = hash2D(ix + 1, iz, seed);
    float c = hash2D(ix, iz + 1, seed);
    float d = hash2D(ix + 1, iz + 1, seed);
    return lerpf(lerpf(a, b, ux), lerpf(c, d, ux), uz);
}

float fbm2D(float x, float z, uint64_t seed, int octaves = 4) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * valueNoise2D(x * freq, z * freq, seed + static_cast<uint64_t>(i) * 0x517CC1B727220A95ULL);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.02f;
    }
    return sum / norm;
}

// Ray vs Vertical Cylinder (used for 3D camera occlusion testing against pillars/walls/boulders)
bool rayHitsCylinder(const Vec3& orig, const Vec3& dir, float tMax,
                     const Vec3& base, float radius, float height) {
    float ox = orig.x - base.x;
    float oz = orig.z - base.z;
    float a = dir.x * dir.x + dir.z * dir.z;
    if (a < 1e-8f) {
        if (ox * ox + oz * oz <= radius * radius) {
            float yMin = base.y, yMax = base.y + height;
            if (std::abs(dir.y) < 1e-8f) return (orig.y >= yMin && orig.y <= yMax);
            float t0 = (yMin - orig.y) / dir.y;
            float t1 = (yMax - orig.y) / dir.y;
            if (t0 > t1) std::swap(t0, t1);
            return t1 >= 0.05f && t0 <= tMax;
        }
        return false;
    }
    float b = 2.0f * (ox * dir.x + oz * dir.z);
    float c = ox * ox + oz * oz - radius * radius;
    float disc = b * b - 4.0f * a * c;
    if (disc < 0.0f) return false;
    float sq = std::sqrt(disc);
    float t0 = (-b - sq) / (2.0f * a);
    float t1 = (-b + sq) / (2.0f * a);
    for (float t : {t0, t1}) {
        if (t >= 0.15f && t <= tMax - 0.35f) {
            float y = orig.y + dir.y * t;
            if (y >= base.y && y <= base.y + height) return true;
        }
    }
    return false;
}

bool isOccluderKind(EntityKind k) {
    return k == EntityKind::PropPillar ||
           k == EntityKind::PropBoulder ||
           k == EntityKind::ColliderWall;
}

} // namespace

bool ZoneData::trySampleHeightLocal(float lx, float lz, float& outHeight) const noexcept {
    if (!hasValidHeightGrid() || !std::isfinite(lx) || !std::isfinite(lz)) {
        outHeight = 0.0f;
        return false;
    }
    float u = clampf(lx / sizeM, 0.0f, 1.0f) * static_cast<float>(kGridRes - 1);
    float v = clampf(lz / sizeM, 0.0f, 1.0f) * static_cast<float>(kGridRes - 1);
    int ix = std::min(kGridRes - 2, std::max(0, static_cast<int>(std::floor(u))));
    int iz = std::min(kGridRes - 2, std::max(0, static_cast<int>(std::floor(v))));
    float fx = u - static_cast<float>(ix);
    float fz = v - static_cast<float>(iz);
    float h00 = heights[static_cast<size_t>(iz) * kGridRes + static_cast<size_t>(ix)];
    float h10 = heights[static_cast<size_t>(iz) * kGridRes + static_cast<size_t>(ix + 1)];
    float h01 = heights[static_cast<size_t>(iz + 1) * kGridRes + static_cast<size_t>(ix)];
    float h11 = heights[static_cast<size_t>(iz + 1) * kGridRes + static_cast<size_t>(ix + 1)];
    outHeight = lerpf(lerpf(h00, h10, fx), lerpf(h01, h11, fx), fz);
    return std::isfinite(outHeight);
}

float ZoneData::sampleHeightLocal(float lx, float lz) const {
    float h = 0.0f;
    return trySampleHeightLocal(lx, lz, h) ? h : 0.0f;
}

GeneratedWorld generateAndVerifyWorld100(const WorldGenConfig& cfg) {
    auto tStart = std::chrono::steady_clock::now();

    GeneratedWorld w;
    w.config = cfg;

    // Validate configuration bounds before allocating or casting 16-bit zone IDs.
    if (cfg.gridN <= 0 ||
        static_cast<uint64_t>(cfg.gridN) * static_cast<uint64_t>(cfg.gridN) > 65535ULL) {
        w.qa.configValid = false;
        w.qa.passed = false;
        w.qa.error = "Invalid gridN: must satisfy 1 <= gridN and gridN*gridN <= 65535";
        return w;
    }
    if (!std::isfinite(cfg.zoneSizeM) || cfg.zoneSizeM < 16.0f) {
        w.qa.configValid = false;
        w.qa.passed = false;
        w.qa.error = "Invalid zoneSizeM: must be finite and >= 16.0 m";
        return w;
    }
    if (!std::isfinite(cfg.agentRadius) || cfg.agentRadius <= 0.0f || cfg.agentRadius >= 0.25f * cfg.zoneSizeM) {
        w.qa.configValid = false;
        w.qa.passed = false;
        w.qa.error = "Invalid agentRadius: must be finite, > 0, and < 0.25 * zoneSizeM";
        return w;
    }
    if (!std::isfinite(cfg.maxWalkableSlopeDeg) || cfg.maxWalkableSlopeDeg <= 0.0f || cfg.maxWalkableSlopeDeg >= 89.0f) {
        w.qa.configValid = false;
        w.qa.passed = false;
        w.qa.error = "Invalid maxWalkableSlopeDeg: must be finite and in (0, 89) deg";
        return w;
    }
    if (cfg.targetEntitiesPerZone < 0 || cfg.targetEntitiesPerZone > 10000) {
        w.qa.configValid = false;
        w.qa.passed = false;
        w.qa.error = "Invalid targetEntitiesPerZone: must be in [0, 10000]";
        return w;
    }

    const int G = cfg.gridN;
    const int totalZones = G * G;
    w.zones.resize(static_cast<size_t>(totalZones));

    const float S = cfg.zoneSizeM;
    const float halfS = 0.5f * S;
    const float scaleRatio = S / 100.0f;
    const float cellM = S / static_cast<float>(ZoneData::kGridRes - 1);
    const float maxTanSlope = detTan(cfg.maxWalkableSlopeDeg * kDegToRad);
    const float refTanSlope = detTan(32.0f * kDegToRad);
    const float slopeHeightScale = std::min(1.0f, maxTanSlope / std::max(1e-4f, refTanSlope));
    uint32_t nextEntityId = 1;
    int propPlacementShortfalls = 0;
    int spawnPlacementShortfalls = 0;

    // 1. Deterministically compile each zone via macro-graph + heightfield + local grammar
    for (int gz = 0; gz < G; ++gz) {
        for (int gx = 0; gx < G; ++gx) {
            uint16_t zid = static_cast<uint16_t>(gz * G + gx);
            ZoneData& z = w.zones[zid];
            z.zoneId = zid;
            z.gx = gx;
            z.gz = gz;
            z.seed = cfg.worldSeed ^ (static_cast<uint64_t>(zid + 1) * 0x9E3779B97F4A7C15ULL);
            z.originX = static_cast<float>(gx) * S;
            z.originZ = static_cast<float>(gz) * S;
            z.sizeM = S;
            z.centerX = z.originX + halfS;
            z.centerZ = z.originZ + halfS;

            // Assign 3 archetypes across regions for diverse 3D topologies
            if (gx < 3)            z.archetype = ZoneArchetype::Dungeon;
            else if (gx < 7)       z.archetype = ZoneArchetype::Terraced;
            else                   z.archetype = ZoneArchetype::OutdoorArena;

            z.hasUpperLayer = (z.archetype == ZoneArchetype::Dungeon || z.archetype == ZoneArchetype::Terraced);
            z.hasApex = ((zid % 10 == 4) || (zid == totalZones - 1));

            SplitMix64 rng(z.seed);

            // Heightfield (global continuous macro field + gentle archetype shaping so zone borders stitch cleanly)
            constexpr int R = ZoneData::kGridRes;
            z.heights.assign(static_cast<size_t>(R) * R, 0.0f);
            z.walkable.assign(static_cast<size_t>(R) * R, 1);

            for (int iz = 0; iz < R; ++iz) {
                for (int ix = 0; ix < R; ++ix) {
                    float lx = static_cast<float>(ix) * cellM;
                    float lz = static_cast<float>(iz) * cellM;
                    float wx = z.originX + lx;
                    float wz = z.originZ + lz;

                    // Global smooth heightfield scaled by slope limit for seamless inter-zone continuity
                    float macroH = fbm2D(wx * 0.0085f, wz * 0.0085f, cfg.worldSeed, 4) * (5.2f * slopeHeightScale);

                    // Distance from zone center & cross-corridors (scaled from zoneSizeM)
                    float dxC = lx - halfS;
                    float dzC = lz - halfS;
                    float edgeDist = std::min({lx, S - lx, lz, S - lz});
                    float interiorBlend = clampf((edgeDist - 0.08f * S) / (0.14f * S), 0.0f, 1.0f);

                    float localDelta = 0.0f;
                    if (z.archetype == ZoneArchetype::Dungeon) {
                        float corner = clampf((std::abs(dxC) + std::abs(dzC) - 0.34f * S) / (0.28f * S), 0.0f, 1.0f);
                        localDelta = corner * 2.2f * slopeHeightScale;
                    } else if (z.archetype == ZoneArchetype::Terraced) {
                        float rad = std::sqrt(dxC * dxC + dzC * dzC);
                        float terrace = clampf((rad - 0.24f * S) / (0.22f * S), 0.0f, 1.0f) * 2.6f * slopeHeightScale;
                        localDelta = terrace;
                    } else {
                        float rad = std::sqrt(dxC * dxC + dzC * dzC);
                        float rim = clampf((rad - 0.28f * S) / (0.24f * S), 0.0f, 1.0f) * 3.4f * slopeHeightScale;
                        float detail = (fbm2D(wx * 0.03f, wz * 0.03f, z.seed, 3) - 0.5f) * 1.4f * slopeHeightScale;
                        localDelta = rim + detail;
                    }

                    z.heights[static_cast<size_t>(iz) * R + static_cast<size_t>(ix)] =
                        macroH + localDelta * interiorBlend;
                }
            }

            // Thermal slope smoothing guarantee using positive target slope strictly below maxWalkableSlopeDeg
            const float smoothSlopeDeg = std::max(0.1f, cfg.maxWalkableSlopeDeg * 0.89f);
            const float maxStepDh = cellM * detTan(smoothSlopeDeg * kDegToRad);
            for (int iter = 0; iter < 12; ++iter) {
                for (int iz = 1; iz < R - 1; ++iz) {
                    for (int ix = 1; ix < R - 1; ++ix) {
                        float& hc = z.heights[static_cast<size_t>(iz) * R + static_cast<size_t>(ix)];
                        const int nb[4] = {(iz - 1) * R + ix, (iz + 1) * R + ix, iz * R + (ix - 1), iz * R + (ix + 1)};
                        for (int k = 0; k < 4; ++k) {
                            float diff = hc - z.heights[static_cast<size_t>(nb[k])];
                            if (diff > maxStepDh) {
                                float corr = 0.45f * (diff - maxStepDh);
                                hc -= corr;
                                z.heights[static_cast<size_t>(nb[k])] += corr;
                            }
                        }
                    }
                }
            }

            // Inter-zone portal graph scaled cleanly from zoneSizeM (4-neighbor connected lattice)
            const float portalMargin = std::min(2.0f, 0.05f * S);
            const int dxs[4] = {1, -1, 0, 0};
            const int dzs[4] = {0, 0, 1, -1};
            for (int d = 0; d < 4; ++d) {
                int nx = gx + dxs[d], nz = gz + dzs[d];
                if (nx >= 0 && nx < G && nz >= 0 && nz < G) {
                    float px = (dxs[d] == 1) ? (S - portalMargin) : ((dxs[d] == -1) ? portalMargin : halfS);
                    float pz = (dzs[d] == 1) ? (S - portalMargin) : ((dzs[d] == -1) ? portalMargin : halfS);
                    float py = z.sampleHeightLocal(px, pz);
                    z.portals.push_back({static_cast<uint16_t>(nz * G + nx), {z.originX + px, py, z.originZ + pz}, 6.0f});
                }
            }

            // --- Procedural Entity Grammar respecting targetEntitiesPerZone and zoneSizeM ---
            int targetProps = 0;
            int targetSpawns = 0;
            if (cfg.targetEntitiesPerZone == 128) {
                targetProps = 92;
                targetSpawns = 36;
            } else if (cfg.targetEntitiesPerZone > 0) {
                targetProps = static_cast<int>(std::floor(static_cast<float>(cfg.targetEntitiesPerZone) * 0.72f));
                targetSpawns = cfg.targetEntitiesPerZone - targetProps;
                if (targetSpawns == 0) {
                    targetSpawns = 1;
                    targetProps = cfg.targetEntitiesPerZone - 1;
                }
            }
            z.entities.reserve(static_cast<size_t>(cfg.targetEntitiesPerZone));

            const float propMinOff = 0.16f * S;
            const float propMaxOff = 0.44f * S;
            const float propRetryMin = 0.15f * S;
            const float propRetryMax = 0.45f * S;
            const float propMinSep = std::max(1.2f, 2.5f * std::min(1.0f, scaleRatio));
            const float propMinSep2 = propMinSep * propMinSep;
            const float corridorHalf = 0.15f * S;

            // Place props/colliders in the 4 architectural quadrants / perimeter alcoves (checked placements only!)
            for (int p = 0; p < targetProps; ++p) {
                int quad = p & 3;
                float qSignX = (quad & 1) ? 1.0f : -1.0f;
                float qSignZ = (quad & 2) ? 1.0f : -1.0f;

                float lx = halfS + qSignX * rng.range(propMinOff, propMaxOff);
                float lz = halfS + qSignZ * rng.range(propMinOff, propMaxOff);

                bool placed = false;
                for (int tries = 0; tries < 20; ++tries) {
                    bool clash = false;
                    for (const auto& ex : z.entities) {
                        float dx = (z.originX + lx) - ex.x;
                        float dz = (z.originZ + lz) - ex.z;
                        if (dx * dx + dz * dz < propMinSep2) { clash = true; break; }
                    }
                    if (!clash) { placed = true; break; }
                    lx = halfS + qSignX * rng.range(propRetryMin, propRetryMax);
                    lz = halfS + qSignZ * rng.range(propRetryMin, propRetryMax);
                }
                if (!placed) {
                    ++propPlacementShortfalls;
                    continue;
                }

                EntityKind kind = EntityKind::PropCrate;
                float rad = 0.7f, ht = 1.1f;
                if (p < 16) {
                    kind = (z.archetype == ZoneArchetype::OutdoorArena) ? EntityKind::PropBoulder : EntityKind::PropPillar;
                    rad = rng.range(0.85f, 1.35f) * std::min(1.0f, scaleRatio);
                    ht = rng.range(2.6f, 4.2f);
                } else if (p < 32) {
                    kind = EntityKind::ColliderWall;
                    rad = rng.range(1.1f, 1.6f) * std::min(1.0f, scaleRatio);
                    ht = rng.range(2.2f, 3.4f);
                } else {
                    kind = EntityKind::PropCrate;
                    rad = rng.range(0.45f, 0.85f) * std::min(1.0f, scaleRatio);
                    ht = rng.range(0.65f, 1.25f);
                }

                uint8_t layer = (z.hasUpperLayer && (p % 7 == 0)) ? 1 : 0;
                float y = z.sampleHeightLocal(lx, lz) + (layer ? 3.5f : 0.0f);

                WorldEntity e;
                e.id = nextEntityId++;
                e.zoneId = zid;
                e.floorLayer = layer;
                e.kind = kind;
                e.x = z.originX + lx;
                e.y = y;
                e.z = z.originZ + lz;
                e.radius = rad;
                e.height = ht;
                e.yaw = rng.range(0.0f, 2.0f * kPi);
                z.entities.push_back(e);

                // Mark ground heightfield cell under tall solid props as non-walkable only if away from corridors
                if (layer == 0 && rad >= 1.0f * std::min(1.0f, scaleRatio) &&
                    std::abs(lx - halfS) > corridorHalf && std::abs(lz - halfS) > corridorHalf) {
                    int cix = static_cast<int>(clampf(std::round(lx / cellM), 1.0f, float(R - 2)));
                    int ciz = static_cast<int>(clampf(std::round(lz / cellM), 1.0f, float(R - 2)));
                    z.walkable[static_cast<size_t>(ciz) * R + static_cast<size_t>(cix)] = 0;
                }
            }

            // Helper: strict spawn placement validity check (walkable cell + full collider & agent clearance)
            auto isSpawnPlacementValid = [&](float lx, float lz, bool strictAllEnts) -> bool {
                if (lx < cellM || lx > S - cellM || lz < cellM || lz > S - cellM) return false;
                int cix = std::clamp(static_cast<int>(std::round(lx / cellM)), 1, R - 2);
                int ciz = std::clamp(static_cast<int>(std::round(lz / cellM)), 1, R - 2);
                if (!z.walkable[static_cast<size_t>(ciz) * R + static_cast<size_t>(cix)]) return false;
                int walkNb = 0;
                if (z.walkable[static_cast<size_t>(ciz) * R + static_cast<size_t>(cix - 1)]) ++walkNb;
                if (z.walkable[static_cast<size_t>(ciz) * R + static_cast<size_t>(cix + 1)]) ++walkNb;
                if (z.walkable[static_cast<size_t>(ciz - 1) * R + static_cast<size_t>(cix)]) ++walkNb;
                if (z.walkable[static_cast<size_t>(ciz + 1) * R + static_cast<size_t>(cix)]) ++walkNb;
                if (walkNb < 2) return false;
                for (const auto& ex : z.entities) {
                    if (ex.floorLayer != 0) continue;
                    if (!strictAllEnts && !isOccluderKind(ex.kind)) continue;
                    float dx = (z.originX + lx) - ex.x;
                    float dz = (z.originZ + lz) - ex.z;
                    float minClr = ex.radius + cfg.agentRadius * (strictAllEnts ? 2.2f : 1.4f);
                    if (dx * dx + dz * dz < minClr * minClr) return false;
                }
                return true;
            };

            // Place spawn nodes strictly on checked open walkable cells with full collider clearance (0 deadlocks!)
            for (int s = 0; s < targetSpawns; ++s) {
                EntityKind kind = EntityKind::SpawnMob;
                if (s == 0)                   kind = EntityKind::SpawnPlayer;
                else if (s == 1 && z.hasApex) kind = EntityKind::SpawnApex;
                else if (s <= 5)              kind = EntityKind::SpawnElite;

                float lx = halfS, lz = halfS;
                bool ok = false;
                if (s == 0) {
                    lx = halfS;
                    lz = 0.36f * S;
                    ok = isSpawnPlacementValid(lx, lz, false);
                } else if (s == 1 && z.hasApex) {
                    lx = halfS;
                    lz = 0.56f * S;
                    ok = isSpawnPlacementValid(lx, lz, false);
                }
                if (!ok) {
                    for (int tries = 0; tries < 32; ++tries) {
                        if ((s + tries) & 1) {
                            if (tries & 2) {
                                lx = rng.range(0.10f * S, 0.90f * S);
                                lz = rng.range(0.43f * S, 0.57f * S);
                            } else {
                                lx = rng.range(0.43f * S, 0.57f * S);
                                lz = rng.range(0.10f * S, 0.90f * S);
                            }
                        } else {
                            float ang = rng.range(0.0f, 2.0f * kPi);
                            float r = rng.range(0.03f * S, 0.135f * S);
                            lx = halfS + ae::core::det_cos(ang) * r;
                            lz = halfS + ae::core::det_sin(ang) * r;
                        }
                        if (isSpawnPlacementValid(lx, lz, true)) {
                            ok = true;
                            break;
                        }
                    }
                }
                if (!ok) {
                    // Deterministic checked corridor sweep fallback (never inserts an unchecked colliding spawn!)
                    const float step = std::max(cfg.agentRadius * 2.2f, 0.022f * S);
                    for (int gzOff = -3; gzOff <= 3 && !ok; ++gzOff) {
                        for (int gxOff = -3; gxOff <= 3 && !ok; ++gxOff) {
                            float candX = halfS + static_cast<float>(gxOff) * step;
                            float candZ = halfS + static_cast<float>(gzOff) * step;
                            if (isSpawnPlacementValid(candX, candZ, false)) {
                                lx = candX;
                                lz = candZ;
                                ok = true;
                            }
                        }
                    }
                }
                if (!ok) {
                    ++spawnPlacementShortfalls;
                    continue;
                }

                WorldEntity e;
                e.id = nextEntityId++;
                e.zoneId = zid;
                e.floorLayer = 0;
                e.kind = kind;
                e.x = z.originX + lx;
                e.y = z.sampleHeightLocal(lx, lz);
                e.z = z.originZ + lz;
                e.radius = (kind == EntityKind::SpawnApex) ? 1.2f : cfg.agentRadius;
                e.height = (kind == EntityKind::SpawnApex) ? 2.8f : 1.8f;
                e.yaw = rng.range(0.0f, 2.0f * kPi);
                z.entities.push_back(e);
            }
        }
    }

    // Flatten entity list for global spatial indexing
    w.allEntities.reserve(static_cast<size_t>(totalZones) * static_cast<size_t>(cfg.targetEntitiesPerZone));
    for (const auto& z : w.zones) {
        w.allEntities.insert(w.allEntities.end(), z.entities.begin(), z.entities.end());
    }

    // --- 2. Automated Topology, Slope, Deadlock & 3D Camera Occlusion QA ---
    WorldTopologyQaReport qa;
    qa.configValid = true;
    qa.totalZones = totalZones;
    qa.totalEntities = static_cast<int>(w.allEntities.size());
    qa.propPlacementShortfalls = propPlacementShortfalls;
    qa.spawnPlacementShortfalls = spawnPlacementShortfalls;

    // 2a. Intra-zone slope check + intra-zone BFS connectivity to zone center & all 4 border portals
    constexpr int R = ZoneData::kGridRes;
    std::vector<uint8_t> zoneInternallyConnected(totalZones, 0);
    std::vector<std::vector<uint8_t>> zoneReachMap(totalZones);

    for (int zid = 0; zid < totalZones; ++zid) {
        const auto& z = w.zones[zid];
        for (int iz = 0; iz < R; ++iz) {
            for (int ix = 0; ix < R; ++ix) {
                if (!z.walkable[iz * R + ix]) continue;
                ++qa.walkableCells;
                float hc = z.heights[iz * R + ix];
                float maxGrad = 0.0f;
                if (ix + 1 < R) maxGrad = std::max(maxGrad, std::abs(z.heights[iz * R + ix + 1] - hc) / cellM);
                if (iz + 1 < R) maxGrad = std::max(maxGrad, std::abs(z.heights[(iz + 1) * R + ix] - hc) / cellM);
                float deg = ae::core::det_atan2(maxGrad, 1.0f) / kDegToRad;
                qa.maxObservedWalkableSlopeDeg = std::max(qa.maxObservedWalkableSlopeDeg, deg);
                if (maxGrad > maxTanSlope + 1e-4f) ++qa.slopeViolations;
            }
        }

        // BFS from zone center cell (R/2, R/2)
        std::vector<uint8_t> vis(R * R, 0);
        std::queue<int> q;
        int startCell = (R / 2) * R + (R / 2);
        if (z.walkable[startCell]) {
            vis[startCell] = 1;
            q.push(startCell);
        }
        while (!q.empty()) {
            int cur = q.front(); q.pop();
            int cx = cur % R, cz = cur / R;
            for (int k = 0; k < 4; ++k) {
                int nx = cx + (k == 0 ? -1 : (k == 1 ? 1 : 0));
                int nz = cz + (k == 2 ? -1 : (k == 3 ? 1 : 0));
                if (nx < 0 || nx >= R || nz < 0 || nz >= R) continue;
                int nid = nz * R + nx;
                if (!vis[nid] && z.walkable[nid]) {
                    vis[nid] = 1;
                    q.push(nid);
                }
            }
        }

        // Check all portals are reachable inside this zone
        bool allPortalsOk = true;
        for (const auto& pt : z.portals) {
            int px = std::clamp(static_cast<int>(std::round((pt.entryPos.x - z.originX) / cellM)), 0, R - 1);
            int pz = std::clamp(static_cast<int>(std::round((pt.entryPos.z - z.originZ) / cellM)), 0, R - 1);
            if (!vis[pz * R + px]) allPortalsOk = false;
        }
        zoneInternallyConnected[zid] = allPortalsOk ? 1 : 0;
        zoneReachMap[zid] = std::move(vis);
    }

    // 2b. Macro 100-zone graph BFS from Zone 0
    std::vector<uint8_t> zVis(totalZones, 0);
    std::queue<uint16_t> zq;
    if (zoneInternallyConnected[0]) {
        zVis[0] = 1;
        zq.push(0);
    }
    while (!zq.empty()) {
        uint16_t cur = zq.front(); zq.pop();
        for (const auto& pt : w.zones[cur].portals) {
            if (!zVis[pt.targetZoneId] && zoneInternallyConnected[pt.targetZoneId]) {
                zVis[pt.targetZoneId] = 1;
                zq.push(pt.targetZoneId);
            }
        }
    }
    qa.reachableZones = static_cast<int>(std::count(zVis.begin(), zVis.end(), 1));
    qa.zoneConnectivityPct = 100.0 * static_cast<double>(qa.reachableZones) / static_cast<double>(totalZones);

    // 2c. Spawn deadlock & 3D camera occlusion check across all 100 zones
    const float pitch47 = 47.0f * kDegToRad;
    const float camDistTop = 18.0f;
    const float camDistOrbit = 8.5f;

    for (const auto& z : w.zones) {
        const auto& vis = zoneReachMap[z.zoneId];
        for (const auto& e : z.entities) {
            if (e.kind == EntityKind::SpawnPlayer || e.kind == EntityKind::SpawnMob ||
                e.kind == EntityKind::SpawnElite || e.kind == EntityKind::SpawnApex) {
                ++qa.totalSpawnNodes;

                float lx = e.x - z.originX;
                float lz = e.z - z.originZ;
                int cix = std::clamp(static_cast<int>(std::round(lx / cellM)), 0, R - 1);
                int ciz = std::clamp(static_cast<int>(std::round(lz / cellM)), 0, R - 1);

                bool reachable = (zVis[z.zoneId] != 0) && (vis[ciz * R + cix] != 0);
                if (reachable) ++qa.reachableSpawnNodes;

                // Count walkable neighbors + collider clearance
                int walkNb = 0;
                if (cix > 0 && z.walkable[ciz * R + cix - 1]) ++walkNb;
                if (cix + 1 < R && z.walkable[ciz * R + cix + 1]) ++walkNb;
                if (ciz > 0 && z.walkable[(ciz - 1) * R + cix]) ++walkNb;
                if (ciz + 1 < R && z.walkable[(ciz + 1) * R + cix]) ++walkNb;

                bool overlapsCollider = false;
                for (const auto& prop : z.entities) {
                    if (!isOccluderKind(prop.kind) || prop.floorLayer != 0) continue;
                    float dx = e.x - prop.x;
                    float dz = e.z - prop.z;
                    float minD = prop.radius + cfg.agentRadius * 1.4f;
                    if (dx * dx + dz * dz < minD * minD) { overlapsCollider = true; break; }
                }
                if (!reachable || walkNb < 2 || overlapsCollider) {
                    ++qa.spawnDeadlocks;
                }

                // 3D Camera Occlusion test on key combat/navigation spawns (Player, Apex, Elites -> 600+ anchors * 9 rays)
                if (e.kind == EntityKind::SpawnPlayer || e.kind == EntityKind::SpawnApex || e.kind == EntityKind::SpawnElite) {
                    Vec3 target{e.x, e.y + 1.35f, e.z};

                    // (i) 47-deg isometric/top-down action camera ray
                    Vec3 camTop{
                        target.x,
                        target.y + camDistTop * ae::core::det_sin(pitch47),
                        target.z + camDistTop * ae::core::det_cos(pitch47)
                    };
                    Vec3 dirTop = target - camTop;
                    float lenTop = length3(dirTop);
                    dirTop = dirTop * (1.0f / lenTop);
                    bool occTop = false;
                    for (const auto& prop : z.entities) {
                        if (!isOccluderKind(prop.kind)) continue;
                        if (rayHitsCylinder(camTop, dirTop, lenTop, {prop.x, prop.y, prop.z}, prop.radius, prop.height)) {
                            occTop = true;
                            break;
                        }
                    }
                    ++qa.cameraRaysTested;
                    if (occTop) ++qa.topDownOccludedRays;

                    // (ii) 8-yaw 3rd-person orbit camera rays
                    for (int yIdx = 0; yIdx < 8; ++yIdx) {
                        float yaw = static_cast<float>(yIdx) * (2.0f * kPi / 8.0f);
                        Vec3 camOrb{
                            target.x + ae::core::det_cos(yaw) * camDistOrbit,
                            target.y + 3.2f,
                            target.z + ae::core::det_sin(yaw) * camDistOrbit
                        };
                        Vec3 dirOrb = target - camOrb;
                        float lenOrb = length3(dirOrb);
                        dirOrb = dirOrb * (1.0f / lenOrb);
                        bool occOrb = false;
                        for (const auto& prop : z.entities) {
                            if (!isOccluderKind(prop.kind)) continue;
                            if (rayHitsCylinder(camOrb, dirOrb, lenOrb, {prop.x, prop.y, prop.z}, prop.radius, prop.height)) {
                                occOrb = true;
                                break;
                            }
                        }
                        if (occOrb) ++qa.orbitOccludedRays;
                    }
                }
            } else {
                ++qa.totalPropsAndColliders;
            }
        }
    }

    qa.topDownOcclusionPct = (qa.cameraRaysTested > 0)
                                 ? (100.0 * double(qa.topDownOccludedRays) / double(qa.cameraRaysTested))
                                 : 0.0;
    qa.orbitOcclusionPct = (qa.cameraRaysTested > 0)
                               ? (100.0 * double(qa.orbitOccludedRays) / double(qa.cameraRaysTested * 8))
                               : 0.0;

    // Deterministic topology hash over all zones & entities
    uint64_t th = 14695981039346656037ULL;
    for (const auto& z : w.zones) {
        th = fnv1a64(z.heights.data(), z.heights.size() * sizeof(float), th);
        th = fnv1a64(z.entities.data(), z.entities.size() * sizeof(WorldEntity), th);
    }
    qa.topologyHash = hexU64(th);

    auto tEnd = std::chrono::steady_clock::now();
    qa.generationMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

    qa.passed = qa.configValid &&
                (qa.reachableZones == totalZones) &&
                (qa.reachableSpawnNodes == qa.totalSpawnNodes) &&
                (qa.spawnDeadlocks == 0) &&
                (qa.slopeViolations == 0) &&
                (qa.topDownOcclusionPct < 3.0) &&
                (qa.orbitOcclusionPct < 3.0);
    qa.referenceScale10kPassed = qa.passed && (qa.totalEntities >= 10000);

    w.qa = qa;
    return w;
}

} // namespace ae::world
