#include "ae/world/aepak.hpp"
#include "ae/core/det_math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace ae::world {

namespace {

inline uint64_t alignUp(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

#if defined(_WIN32)
using AepakFile = std::FILE*;
inline bool aepakFileValid(AepakFile f) { return f != nullptr; }
inline AepakFile aepakOpenWrite(const std::string& p) { return std::fopen(p.c_str(), "wb"); }
inline AepakFile aepakOpenRead(const std::string& p) { return std::fopen(p.c_str(), "rb"); }
inline bool aepakClose(AepakFile f) { return !f || (std::fclose(f) == 0); }
inline bool aepakSync(AepakFile f) { return !f || (std::fflush(f) == 0); }
inline bool aepakFileSize(AepakFile f, uint64_t& outSize) {
    if (!f) return false;
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    long long sz = _ftelli64(f);
    if (sz < 0) return false;
    outSize = static_cast<uint64_t>(sz);
    return true;
}

bool writeAllFd(AepakFile f, const void* buf, size_t len) {
    return f && (len == 0 || std::fwrite(buf, 1, len, f) == len);
}

bool pwriteAllFd(AepakFile f, const void* buf, size_t len, uint64_t fileOff) {
    if (!f) return false;
    if (_fseeki64(f, static_cast<long long>(fileOff), SEEK_SET) != 0) return false;
    return len == 0 || std::fwrite(buf, 1, len, f) == len;
}

bool preadAllFd(AepakFile f, void* buf, size_t len, uint64_t fileOff) {
    if (!f) return false;
    if (_fseeki64(f, static_cast<long long>(fileOff), SEEK_SET) != 0) return false;
    return len == 0 || std::fread(buf, 1, len, f) == len;
}
#else
using AepakFile = int;
inline bool aepakFileValid(AepakFile fd) { return fd >= 0; }
inline AepakFile aepakOpenWrite(const std::string& p) { return ::open(p.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644); }
inline AepakFile aepakOpenRead(const std::string& p) { return ::open(p.c_str(), O_RDONLY); }
inline bool aepakClose(AepakFile fd) { return fd < 0 || (::close(fd) == 0); }
inline bool aepakSync(AepakFile fd) { return fd < 0 || (::fsync(fd) == 0); }
inline bool aepakFileSize(AepakFile fd, uint64_t& outSize) {
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) return false;
    outSize = static_cast<uint64_t>(st.st_size);
    return true;
}

bool writeAllFd(int fd, const void* buf, size_t len) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, p + off, len - off);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool pwriteAllFd(int fd, const void* buf, size_t len, uint64_t fileOff) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::pwrite(fd, p + off, len - off, static_cast<off_t>(fileOff + off));
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

bool preadAllFd(int fd, void* buf, size_t len, uint64_t fileOff) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::pread(fd, p + off, len - off, static_cast<off_t>(fileOff + off));
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}
#endif

// Build deterministic procedural 3D manifold mesh for a static prop in world coordinates (0% random padding!)
void appendPropGeometry(const WorldEntity& e,
                        std::vector<PackedVertex>& verts,
                        std::vector<uint32_t>& indices) {
    const uint32_t baseV = static_cast<uint32_t>(verts.size());
    const float cy = ae::core::det_cos(e.yaw);
    const float sy = ae::core::det_sin(e.yaw);

    if (e.kind == EntityKind::PropPillar) {
        // Fluted architectural stone column: 20 radial segments x 9 rings + top/bottom caps
        constexpr int kSeg = 20;
        constexpr int kRings = 9;
        for (int r = 0; r < kRings; ++r) {
            float v = static_cast<float>(r) / static_cast<float>(kRings - 1);
            float y = e.y + v * e.height;
            // Subtle architectural base/capital flare
            float flare = (r == 0 || r == kRings - 1) ? 1.15f : ((r == 1 || r == kRings - 2) ? 1.05f : 1.0f);
            for (int s = 0; s < kSeg; ++s) {
                float u = static_cast<float>(s) / static_cast<float>(kSeg);
                float ang = u * 2.0f * kPi + e.yaw;
                float flute = 1.0f - 0.04f * ae::core::det_sin(ang * 10.0f);
                float rad = e.radius * flare * flute;
                float nx = ae::core::det_cos(ang);
                float nz = ae::core::det_sin(ang);
                verts.push_back({e.x + nx * rad, y, e.z + nz * rad, nx, 0.0f, nz, u, v});
            }
        }
        for (int r = 0; r < kRings - 1; ++r) {
            for (int s = 0; s < kSeg; ++s) {
                int sn = (s + 1) % kSeg;
                uint32_t i00 = baseV + r * kSeg + s;
                uint32_t i10 = baseV + r * kSeg + sn;
                uint32_t i01 = baseV + (r + 1) * kSeg + s;
                uint32_t i11 = baseV + (r + 1) * kSeg + sn;
                indices.push_back(i00); indices.push_back(i10); indices.push_back(i11);
                indices.push_back(i00); indices.push_back(i11); indices.push_back(i01);
            }
        }
        // Top cap center
        uint32_t topCenter = static_cast<uint32_t>(verts.size());
        verts.push_back({e.x, e.y + e.height, e.z, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f});
        uint32_t topRing = baseV + (kRings - 1) * kSeg;
        for (int s = 0; s < kSeg; ++s) {
            uint32_t sn = (s + 1) % kSeg;
            indices.push_back(topCenter); indices.push_back(topRing + s); indices.push_back(topRing + sn);
        }
    } else if (e.kind == EntityKind::PropBoulder) {
        // Faceted displaced geological boulder: 11 lat rings x 18 lon segments
        constexpr int kLat = 11;
        constexpr int kLon = 18;
        SplitMix64 rng(uint64_t(e.id) * 0x9E3779B97F4A7C15ULL ^ 0xB001DE4ULL);
        float p1 = rng.range(0.0f, 6.28f), p2 = rng.range(0.0f, 6.28f);
        for (int la = 0; la < kLat; ++la) {
            float v = static_cast<float>(la) / static_cast<float>(kLat - 1);
            float theta = v * kPi;
            float st = ae::core::det_sin(theta), ct = ae::core::det_cos(theta);
            for (int lo = 0; lo < kLon; ++lo) {
                float u = static_cast<float>(lo) / static_cast<float>(kLon);
                float phi = u * 2.0f * kPi + e.yaw;
                float cp = ae::core::det_cos(phi), sp = ae::core::det_sin(phi);
                float nx = st * cp, ny = ct, nz = st * sp;
                float disp = 1.0f + 0.14f * ae::core::det_sin(3.0f * phi + p1) * st + 0.09f * ae::core::det_cos(4.0f * theta + p2);
                float rx = e.radius * disp;
                float ry = (e.height * 0.5f) * disp;
                verts.push_back({e.x + nx * rx, e.y + ry + ny * ry, e.z + nz * rx, nx, ny, nz, u, v});
            }
        }
        for (int la = 0; la < kLat - 1; ++la) {
            for (int lo = 0; lo < kLon; ++lo) {
                int ln = (lo + 1) % kLon;
                uint32_t i00 = baseV + la * kLon + lo;
                uint32_t i10 = baseV + la * kLon + ln;
                uint32_t i01 = baseV + (la + 1) * kLon + lo;
                uint32_t i11 = baseV + (la + 1) * kLon + ln;
                indices.push_back(i00); indices.push_back(i01); indices.push_back(i11);
                indices.push_back(i00); indices.push_back(i11); indices.push_back(i10);
            }
        }
    } else {
        // Architectural wall / masonry block / wooden crate: 6-face subdivided beveled mesh (6x6 grid per face)
        constexpr int kSub = 5; // 6x6 verts per face = 216 verts, 300 tris
        float hx = e.radius * ((e.kind == EntityKind::ColliderWall) ? 1.15f : 0.85f);
        float hy = e.height * 0.5f;
        float hz = e.radius * ((e.kind == EntityKind::ColliderWall) ? 0.55f : 0.85f);

        auto emitFace = [&](Vec3 nLocal, Vec3 uAxis, Vec3 vAxis) {
            uint32_t fBase = static_cast<uint32_t>(verts.size());
            Vec3 nWorld{nLocal.x * cy - nLocal.z * sy, nLocal.y, nLocal.x * sy + nLocal.z * cy};
            for (int j = 0; j <= kSub; ++j) {
                float tv = static_cast<float>(j) / static_cast<float>(kSub);
                float sv = tv * 2.0f - 1.0f;
                for (int i = 0; i <= kSub; ++i) {
                    float tu = static_cast<float>(i) / static_cast<float>(kSub);
                    float su = tu * 2.0f - 1.0f;
                    Vec3 pLoc = nLocal + uAxis * su + vAxis * sv;
                    float lx = pLoc.x * hx;
                    float ly = pLoc.y * hy;
                    float lz = pLoc.z * hz;
                    float wx = e.x + lx * cy - lz * sy;
                    float wy = e.y + hy + ly;
                    float wz = e.z + lx * sy + lz * cy;
                    verts.push_back({wx, wy, wz, nWorld.x, nWorld.y, nWorld.z, tu, tv});
                }
            }
            int row = kSub + 1;
            for (int j = 0; j < kSub; ++j) {
                for (int i = 0; i < kSub; ++i) {
                    uint32_t i00 = fBase + j * row + i;
                    uint32_t i10 = fBase + j * row + (i + 1);
                    uint32_t i01 = fBase + (j + 1) * row + i;
                    uint32_t i11 = fBase + (j + 1) * row + (i + 1);
                    indices.push_back(i00); indices.push_back(i10); indices.push_back(i11);
                    indices.push_back(i00); indices.push_back(i11); indices.push_back(i01);
                }
            }
        };
        emitFace({0, 1, 0},  {1, 0, 0},  {0, 0, 1});
        emitFace({0, -1, 0}, {1, 0, 0},  {0, 0, -1});
        emitFace({1, 0, 0},  {0, 0, -1}, {0, 1, 0});
        emitFace({-1, 0, 0}, {0, 0, 1},  {0, 1, 0});
        emitFace({0, 0, 1},  {1, 0, 0},  {0, 1, 0});
        emitFace({0, 0, -1}, {-1, 0, 0}, {0, 1, 0});
    }
}

// Deterministic top-down flat binary BVH builder over PropCollider list
int32_t buildBvhRecursive(std::vector<PropCollider>& colliders,
                          int32_t begin,
                          int32_t end,
                          std::vector<BvhNode>& nodes) {
    int32_t nodeIdx = static_cast<int32_t>(nodes.size());
    nodes.push_back(BvhNode{});

    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
    for (int32_t i = begin; i < end; ++i) {
        const auto& c = colliders[i];
        minX = std::min(minX, c.aabbMinX); minY = std::min(minY, c.aabbMinY); minZ = std::min(minZ, c.aabbMinZ);
        maxX = std::max(maxX, c.aabbMaxX); maxY = std::max(maxY, c.aabbMaxY); maxZ = std::max(maxZ, c.aabbMaxZ);
    }
    nodes[nodeIdx].minX = minX; nodes[nodeIdx].minY = minY; nodes[nodeIdx].minZ = minZ;
    nodes[nodeIdx].maxX = maxX; nodes[nodeIdx].maxY = maxY; nodes[nodeIdx].maxZ = maxZ;

    int32_t count = end - begin;
    if (count <= 4) {
        nodes[nodeIdx].leftOrFirst = begin;
        nodes[nodeIdx].rightOrCount = count;
        return nodeIdx;
    }

    float dx = maxX - minX, dz = maxZ - minZ;
    int32_t mid = begin + count / 2;
    if (dx >= dz) {
        std::nth_element(colliders.begin() + begin, colliders.begin() + mid, colliders.begin() + end,
                         [](const PropCollider& a, const PropCollider& b) {
                             return (a.obbCenterX != b.obbCenterX) ? (a.obbCenterX < b.obbCenterX) : (a.entityId < b.entityId);
                         });
    } else {
        std::nth_element(colliders.begin() + begin, colliders.begin() + mid, colliders.begin() + end,
                         [](const PropCollider& a, const PropCollider& b) {
                             return (a.obbCenterZ != b.obbCenterZ) ? (a.obbCenterZ < b.obbCenterZ) : (a.entityId < b.entityId);
                         });
    }

    int32_t leftIdx = buildBvhRecursive(colliders, begin, mid, nodes);
    int32_t rightIdx = buildBvhRecursive(colliders, mid, end, nodes);
    nodes[nodeIdx].leftOrFirst = leftIdx;
    nodes[nodeIdx].rightOrCount = -(rightIdx + 1);
    return nodeIdx;
}

bool isPropColliderEntity(EntityKind k) {
    return k == EntityKind::PropPillar || k == EntityKind::PropBoulder ||
           k == EntityKind::PropCrate || k == EntityKind::ColliderWall;
}

} // namespace

uint64_t DecodedZonePayload::actualDecodedBytes() const {
    uint64_t b = sizeof(DecodedZonePayload);
    b += terrainVertices.size() * sizeof(PackedVertex);
    b += terrainIndices.size() * sizeof(uint32_t);
    b += propVertices.size() * sizeof(PackedVertex);
    b += propIndices.size() * sizeof(uint32_t);
    b += colliders.size() * sizeof(PropCollider);
    b += bvhNodes.size() * sizeof(BvhNode);
    b += navVertices.size() * sizeof(NavVertex);
    b += navPolys.size() * sizeof(NavPoly);
    b += entities.size() * sizeof(WorldEntity);
    b += portals.size() * sizeof(PackedPortal);
    b += spatialHash.estimatedBytes();
    return b;
}

bool DecodedZonePayload::trySampleTerrainHeightWorld(float wx, float wz, float& outHeight) const noexcept {
    if (!hasValidTerrainGrid() || !std::isfinite(wx) || !std::isfinite(wz)) {
        outHeight = 0.0f;
        return false;
    }
    float lx = clampf(wx - originX, 0.0f, sizeM);
    float lz = clampf(wz - originZ, 0.0f, sizeM);
    float u = (lx / sizeM) * static_cast<float>(terrainGridRes - 1);
    float v = (lz / sizeM) * static_cast<float>(terrainGridRes - 1);
    uint32_t ix = std::min<uint32_t>(terrainGridRes - 2, static_cast<uint32_t>(std::max(0.0f, std::floor(u))));
    uint32_t iz = std::min<uint32_t>(terrainGridRes - 2, static_cast<uint32_t>(std::max(0.0f, std::floor(v))));
    float fx = u - static_cast<float>(ix);
    float fz = v - static_cast<float>(iz);
    const size_t r = static_cast<size_t>(terrainGridRes);
    float h00 = terrainVertices[static_cast<size_t>(iz) * r + ix].py;
    float h10 = terrainVertices[static_cast<size_t>(iz) * r + ix + 1u].py;
    float h01 = terrainVertices[static_cast<size_t>(iz + 1u) * r + ix].py;
    float h11 = terrainVertices[static_cast<size_t>(iz + 1u) * r + ix + 1u].py;
    outHeight = lerpf(lerpf(h00, h10, fx), lerpf(h01, h11, fx), fz);
    return std::isfinite(outHeight);
}

float DecodedZonePayload::sampleTerrainHeightWorld(float wx, float wz) const {
    float h = 0.0f;
    return trySampleTerrainHeightWorld(wx, wz, h) ? h : 0.0f;
}

float DecodedZonePayload::queryNearestColliderDist2D(float wx, float wz, uint32_t& outEntityId) const {
    outEntityId = 0;
    if (bvhNodes.empty() || colliders.empty() || !std::isfinite(wx) || !std::isfinite(wz)) return 1e6f;

    float bestDist2 = 1e12f;
    constexpr int kMaxStack = 64;
    int32_t stack[kMaxStack];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        const int32_t idx = stack[--sp];
        if (idx < 0 || static_cast<size_t>(idx) >= bvhNodes.size()) continue;
        const auto& node = bvhNodes[static_cast<size_t>(idx)];
        float cx = clampf(wx, node.minX, node.maxX);
        float cz = clampf(wz, node.minZ, node.maxZ);
        float dx = wx - cx, dz = wz - cz;
        if (dx * dx + dz * dz > bestDist2) continue;

        if (node.rightOrCount > 0) {
            int32_t first = node.leftOrFirst;
            int32_t cnt = node.rightOrCount;
            if (first < 0 || static_cast<uint64_t>(first) + static_cast<uint64_t>(cnt) > colliders.size()) {
                continue;
            }
            for (int32_t i = 0; i < cnt; ++i) {
                const auto& c = colliders[static_cast<size_t>(first + i)];
                if (c.entityId == 0) continue; // skip terrain patch AABBs, measure prop/wall obstacle clearance
                const float ddx = wx - c.obbCenterX;
                const float ddz = wz - c.obbCenterZ;
                float d2 = 0.0f;
                const bool isBoxObb = (c.kind == static_cast<uint8_t>(EntityKind::ColliderWall) ||
                                       c.kind == static_cast<uint8_t>(EntityKind::PropCrate));
                if (isBoxObb && c.obbHalfX > 0.0f && c.obbHalfZ > 0.0f) {
                    // Inverse yaw rotation into collider local OBB space:
                    // world = center + (lx*cy - lz*sy, lx*sy + lz*cy)
                    const float lx =  ddx * c.yawCos + ddz * c.yawSin;
                    const float lz = -ddx * c.yawSin + ddz * c.yawCos;
                    const float ex = std::max(0.0f, std::abs(lx) - c.obbHalfX);
                    const float ez = std::max(0.0f, std::abs(lz) - c.obbHalfZ);
                    d2 = ex * ex + ez * ez;
                } else {
                    const float dist = std::max(0.0f, std::sqrt(ddx * ddx + ddz * ddz) - c.radius);
                    d2 = dist * dist;
                }
                if (d2 < bestDist2) {
                    bestDist2 = d2;
                    outEntityId = c.entityId;
                }
            }
        } else {
            int32_t l = node.leftOrFirst;
            int32_t r = -(node.rightOrCount + 1);
            if (sp + 2 <= kMaxStack) {
                if (r >= 0 && r < static_cast<int32_t>(bvhNodes.size())) stack[sp++] = r;
                if (l >= 0 && l < static_cast<int32_t>(bvhNodes.size())) stack[sp++] = l;
            }
        }
    }
    return std::sqrt(bestDist2);
}

int32_t DecodedZonePayload::findNavPolyAtWorld(float wx, float wz) const {
    if (navPolys.empty() || navVertices.empty() || !std::isfinite(wx) || !std::isfinite(wz)) return -1;
    if (wx < originX || wx > originX + sizeM || wz < originZ || wz > originZ + sizeM) return -1;

    constexpr float kEps = 1e-4f;
    for (size_t i = 0; i < navPolys.size(); ++i) {
        const auto& p = navPolys[i];
        bool vertsOk = true;
        float minX = 1e30f, maxX = -1e30f, minZ = 1e30f, maxZ = -1e30f;
        for (int k = 0; k < 4; ++k) {
            if (p.verts[k] >= navVertices.size()) { vertsOk = false; break; }
            const auto& v = navVertices[p.verts[k]];
            minX = std::min(minX, v.x); maxX = std::max(maxX, v.x);
            minZ = std::min(minZ, v.z); maxZ = std::max(maxZ, v.z);
        }
        if (!vertsOk) continue;
        if (wx < minX - kEps || wx > maxX + kEps || wz < minZ - kEps || wz > maxZ + kEps) continue;

        // Exact convex quad 2D point-in-polygon test
        bool hasPos = false;
        bool hasNeg = false;
        for (int k = 0; k < 4; ++k) {
            const auto& a = navVertices[p.verts[k]];
            const auto& b = navVertices[p.verts[(k + 1) & 3]];
            const float cross = (b.x - a.x) * (wz - a.z) - (b.z - a.z) * (wx - a.x);
            if (cross > kEps) hasPos = true;
            else if (cross < -kEps) hasNeg = true;
        }
        if (!(hasPos && hasNeg)) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

int32_t DecodedZonePayload::findNearestNavPolyAtWorld(float wx, float wz, float* outDistSq) const {
    if (outDistSq) *outDistSq = 1e12f;
    if (navPolys.empty() || !std::isfinite(wx) || !std::isfinite(wz)) return -1;
    int32_t best = -1;
    float bestD2 = 1e12f;
    for (size_t i = 0; i < navPolys.size(); ++i) {
        const auto& p = navPolys[i];
        float dx = wx - p.centerX;
        float dz = wz - p.centerZ;
        float d2 = dx * dx + dz * dz;
        if (d2 < bestD2) {
            bestD2 = d2;
            best = static_cast<int32_t>(i);
        }
    }
    if (outDistSq && best >= 0) *outDistSq = bestD2;
    return best;
}

AepakBuildReport buildAepakFile(const GeneratedWorld& world,
                                const std::string& outPath,
                                uint32_t terrainGridRes,
                                uint32_t navGridRes) {
    AepakBuildReport rep;
    rep.path = outPath;
    rep.zoneCount = static_cast<uint32_t>(world.zones.size());
    rep.xorshiftFillBytes = 0;

    // Shared writer/reader preconditions: validate BEFORE creating or truncating any output file!
    if (outPath.empty() ||
        world.zones.empty() ||
        world.zones.size() > 65535u ||
        world.config.gridN <= 0 ||
        static_cast<uint64_t>(world.config.gridN) * static_cast<uint64_t>(world.config.gridN) != world.zones.size() ||
        !std::isfinite(world.config.zoneSizeM) || world.config.zoneSizeM <= 0.0f ||
        terrainGridRes < 2u || terrainGridRes > 2048u ||
        navGridRes < 1u || navGridRes > 1024u) {
        rep.ok = false;
        return rep;
    }
    std::vector<uint8_t> seenZoneIds(world.zones.size(), 0);
    for (const auto& z : world.zones) {
        if (!z.hasValidHeightGrid() ||
            z.walkable.size() != static_cast<size_t>(ZoneData::kGridRes) * ZoneData::kGridRes ||
            z.zoneId >= world.zones.size() ||
            seenZoneIds[z.zoneId] != 0) {
            rep.ok = false;
            return rep;
        }
        seenZoneIds[z.zoneId] = 1;
    }

    auto t0 = std::chrono::steady_clock::now();

    const std::string tmpPath = outPath + ".tmp";
    AepakFile fd = aepakOpenWrite(tmpPath);
    if (!aepakFileValid(fd)) {
        rep.ok = false;
        return rep;
    }
    auto abortWrite = [&]() -> AepakBuildReport {
        (void)aepakClose(fd);
        std::remove(tmpPath.c_str());
        rep.ok = false;
        return rep;
    };

    const uint64_t tocOffset = kAepakPageAlign;
    const uint64_t tocBytes = static_cast<uint64_t>(world.zones.size()) * sizeof(AepakZoneTocEntry);
    const uint64_t dataStartOffset = alignUp(tocOffset + tocBytes, kAepakPageAlign);
    rep.headerAndTocBytes = dataStartOffset;

    std::vector<AepakZoneTocEntry> toc(world.zones.size());
    std::vector<uint8_t> headPad(dataStartOffset, 0);
    if (!writeAllFd(fd, headPad.data(), headPad.size())) {
        return abortWrite();
    }

    uint64_t cursor = dataStartOffset;

    // Reusable per-zone buffers
    std::vector<PackedVertex> terrainVerts;
    std::vector<uint32_t> terrainIndices;
    std::vector<PackedVertex> propVerts;
    std::vector<uint32_t> propIndices;
    std::vector<PropCollider> colliders;
    std::vector<BvhNode> bvhNodes;
    std::vector<NavVertex> navVerts;
    std::vector<NavPoly> navPolys;
    std::vector<PackedPortal> portals;
    std::vector<uint8_t> chunkBuf;

    for (size_t i = 0; i < world.zones.size(); ++i) {
        const auto& z = world.zones[i];
        const float cellStep = z.sizeM / static_cast<float>(terrainGridRes - 1);

        // 1. Real High-Resolution Terrain Triangle Mesh (vertices + normals + UVs + indices)
        terrainVerts.clear();
        terrainVerts.resize(static_cast<size_t>(terrainGridRes) * terrainGridRes);
        for (uint32_t iz = 0; iz < terrainGridRes; ++iz) {
            float lz = static_cast<float>(iz) * cellStep;
            float v = static_cast<float>(iz) / static_cast<float>(terrainGridRes - 1);
            for (uint32_t ix = 0; ix < terrainGridRes; ++ix) {
                float lx = static_cast<float>(ix) * cellStep;
                float u = static_cast<float>(ix) / static_cast<float>(terrainGridRes - 1);
                float h = z.sampleHeightLocal(lx, lz);
                float hx0 = z.sampleHeightLocal(std::max(0.0f, lx - cellStep), lz);
                float hx1 = z.sampleHeightLocal(std::min(z.sizeM, lx + cellStep), lz);
                float hz0 = z.sampleHeightLocal(lx, std::max(0.0f, lz - cellStep));
                float hz1 = z.sampleHeightLocal(lx, std::min(z.sizeM, lz + cellStep));
                float nx = -(hx1 - hx0) / (2.0f * cellStep);
                float nz = -(hz1 - hz0) / (2.0f * cellStep);
                float ny = 1.0f;
                float invL = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                terrainVerts[iz * terrainGridRes + ix] = {
                    z.originX + lx, h, z.originZ + lz,
                    nx * invL, ny * invL, nz * invL,
                    u, v
                };
            }
        }
        terrainIndices.clear();
        terrainIndices.reserve(static_cast<size_t>(terrainGridRes - 1) * (terrainGridRes - 1) * 6);
        for (uint32_t iz = 0; iz < terrainGridRes - 1; ++iz) {
            for (uint32_t ix = 0; ix < terrainGridRes - 1; ++ix) {
                uint32_t i00 = iz * terrainGridRes + ix;
                uint32_t i10 = i00 + 1;
                uint32_t i01 = (iz + 1) * terrainGridRes + ix;
                uint32_t i11 = i01 + 1;
                terrainIndices.push_back(i00); terrainIndices.push_back(i01); terrainIndices.push_back(i11);
                terrainIndices.push_back(i00); terrainIndices.push_back(i11); terrainIndices.push_back(i10);
            }
        }

        // 2. Real Baked Static Prop 3D Meshes + Prop AABB/OBB Colliders
        propVerts.clear();
        propIndices.clear();
        colliders.clear();
        for (const auto& e : z.entities) {
            if (!isPropColliderEntity(e.kind)) continue;
            appendPropGeometry(e, propVerts, propIndices);

            PropCollider col;
            col.entityId = e.id;
            col.kind = static_cast<uint8_t>(e.kind);
            col.floorLayer = e.floorLayer;
            col.flags = 1;
            float hx = e.radius * ((e.kind == EntityKind::ColliderWall) ? 1.15f : 1.0f);
            float hy = e.height * 0.5f;
            float hz = e.radius * ((e.kind == EntityKind::ColliderWall) ? 0.55f : 1.0f);
            float cy = ae::core::det_cos(e.yaw), sy = ae::core::det_sin(e.yaw);
            float extX = std::abs(cy) * hx + std::abs(sy) * hz;
            float extZ = std::abs(sy) * hx + std::abs(cy) * hz;
            col.obbCenterX = e.x; col.obbCenterY = e.y + hy; col.obbCenterZ = e.z;
            col.obbHalfX = hx; col.obbHalfY = hy; col.obbHalfZ = hz;
            col.aabbMinX = e.x - extX; col.aabbMinY = e.y;            col.aabbMinZ = e.z - extZ;
            col.aabbMaxX = e.x + extX; col.aabbMaxY = e.y + e.height; col.aabbMaxZ = e.z + extZ;
            col.yawCos = cy; col.yawSin = sy;
            col.radius = e.radius; col.height = e.height;
            colliders.push_back(col);
        }
        // Also pack 16x16 terrain patch AABB colliders for broadphase terrain ray/capsule queries
        constexpr uint32_t kPatchN = 16;
        const float patchSpan = z.sizeM / static_cast<float>(kPatchN);
        for (uint32_t pz = 0; pz < kPatchN; ++pz) {
            for (uint32_t px = 0; px < kPatchN; ++px) {
                float x0 = z.originX + px * patchSpan;
                float z0 = z.originZ + pz * patchSpan;
                float x1 = x0 + patchSpan;
                float z1 = z0 + patchSpan;
                float hC = z.sampleHeightLocal((px + 0.5f) * patchSpan, (pz + 0.5f) * patchSpan);
                PropCollider tc;
                tc.entityId = 0; // terrain patch
                tc.kind = 255;
                tc.aabbMinX = x0; tc.aabbMinY = hC - 1.5f; tc.aabbMinZ = z0;
                tc.aabbMaxX = x1; tc.aabbMaxY = hC + 1.5f; tc.aabbMaxZ = z1;
                tc.obbCenterX = 0.5f * (x0 + x1); tc.obbCenterY = hC; tc.obbCenterZ = 0.5f * (z0 + z1);
                tc.obbHalfX = 0.5f * patchSpan; tc.obbHalfY = 1.5f; tc.obbHalfZ = 0.5f * patchSpan;
                colliders.push_back(tc);
            }
        }
        bvhNodes.clear();
        if (!colliders.empty()) {
            bvhNodes.reserve(colliders.size() * 2);
            buildBvhRecursive(colliders, 0, static_cast<int32_t>(colliders.size()), bvhNodes);
        }

        // 3. Real Walkable Navigation Mesh (NavVertex + NavPoly with 4-way neighbor adjacency!)
        const uint32_t nvRes = navGridRes + 1;
        const float navStep = z.sizeM / static_cast<float>(navGridRes);
        navVerts.clear();
        navVerts.resize(static_cast<size_t>(nvRes) * nvRes);
        for (uint32_t iz = 0; iz < nvRes; ++iz) {
            float lz = static_cast<float>(iz) * navStep;
            for (uint32_t ix = 0; ix < nvRes; ++ix) {
                float lx = static_cast<float>(ix) * navStep;
                navVerts[iz * nvRes + ix] = {z.originX + lx, z.sampleHeightLocal(lx, lz), z.originZ + lz};
            }
        }
        std::vector<int32_t> cellToPoly(static_cast<size_t>(navGridRes) * navGridRes, -1);
        navPolys.clear();
        navPolys.reserve(static_cast<size_t>(navGridRes) * navGridRes);
        for (uint32_t cz = 0; cz < navGridRes; ++cz) {
            for (uint32_t cx = 0; cx < navGridRes; ++cx) {
                float lx = (cx + 0.5f) * navStep;
                float lz = (cz + 0.5f) * navStep;
                float wx = z.originX + lx;
                float wz = z.originZ + lz;
                // Check coarse walkability + ground prop obstacle clearance
                int cgx = std::clamp(static_cast<int>(std::round(lx / z.sizeM * (ZoneData::kGridRes - 1))), 0, ZoneData::kGridRes - 1);
                int cgz = std::clamp(static_cast<int>(std::round(lz / z.sizeM * (ZoneData::kGridRes - 1))), 0, ZoneData::kGridRes - 1);
                if (!z.walkable[cgz * ZoneData::kGridRes + cgx]) continue;

                const float agentClearance =
                    (std::isfinite(world.config.agentRadius) && world.config.agentRadius > 0.0f)
                        ? world.config.agentRadius
                        : 0.5f;
                bool blocked = false;
                for (const auto& e : z.entities) {
                    if (e.floorLayer != 0 || !isPropColliderEntity(e.kind)) continue;
                    float dx = wx - e.x, dz = wz - e.z;
                    float r = e.radius + agentClearance;
                    if (dx * dx + dz * dz < r * r) { blocked = true; break; }
                }
                if (blocked) continue;

                int32_t pid = static_cast<int32_t>(navPolys.size());
                cellToPoly[cz * navGridRes + cx] = pid;
                NavPoly np;
                np.verts[0] = cz * nvRes + cx;
                np.verts[1] = cz * nvRes + (cx + 1);
                np.verts[2] = (cz + 1) * nvRes + (cx + 1);
                np.verts[3] = (cz + 1) * nvRes + cx;
                np.centerX = wx;
                np.centerY = z.sampleHeightLocal(lx, lz);
                np.centerZ = wz;
                np.area = navStep * navStep;
                navPolys.push_back(np);
            }
        }
        // Stitch exact 4-neighbor adjacency between walkable NavPolys
        for (uint32_t cz = 0; cz < navGridRes; ++cz) {
            for (uint32_t cx = 0; cx < navGridRes; ++cx) {
                int32_t pid = cellToPoly[cz * navGridRes + cx];
                if (pid < 0) continue;
                auto& np = navPolys[pid];
                np.neighbors[0] = (cx + 1 < navGridRes) ? cellToPoly[cz * navGridRes + (cx + 1)] : -1;
                np.neighbors[1] = (cx > 0)              ? cellToPoly[cz * navGridRes + (cx - 1)] : -1;
                np.neighbors[2] = (cz + 1 < navGridRes) ? cellToPoly[(cz + 1) * navGridRes + cx] : -1;
                np.neighbors[3] = (cz > 0)              ? cellToPoly[(cz - 1) * navGridRes + cx] : -1;
            }
        }

        // 4. Packed Portals
        portals.clear();
        for (const auto& pt : z.portals) {
            portals.push_back({pt.targetZoneId, 0, pt.entryPos.x, pt.entryPos.y, pt.entryPos.z, pt.rampSlopeDeg});
        }

        // Assemble exact ZoneChunkHeader & binary stream (0% XorShift fill, 0 uninitialized padding!)
        ZoneChunkHeader chdr{};
        std::memcpy(chdr.magic, "AEZN0002", 8);
        chdr.version = kZoneChunkVersion;
        chdr.zoneId = z.zoneId;
        chdr.archetype = static_cast<uint8_t>(z.archetype);
        chdr.hasApex = z.hasApex ? 1 : 0;
        chdr.gx = z.gx;
        chdr.gz = z.gz;
        chdr.zoneSeed = z.seed;
        chdr.originX = z.originX;
        chdr.originZ = z.originZ;
        chdr.sizeM = z.sizeM;
        chdr.terrainGridRes = terrainGridRes;
        chdr.navGridRes = navGridRes;
        chdr.terrainVertexCount = static_cast<uint32_t>(terrainVerts.size());
        chdr.terrainIndexCount = static_cast<uint32_t>(terrainIndices.size());
        chdr.propVertexCount = static_cast<uint32_t>(propVerts.size());
        chdr.propIndexCount = static_cast<uint32_t>(propIndices.size());
        chdr.colliderCount = static_cast<uint32_t>(colliders.size());
        chdr.bvhNodeCount = static_cast<uint32_t>(bvhNodes.size());
        chdr.navVertexCount = static_cast<uint32_t>(navVerts.size());
        chdr.navPolyCount = static_cast<uint32_t>(navPolys.size());
        chdr.entityCount = static_cast<uint32_t>(z.entities.size());
        chdr.portalCount = static_cast<uint32_t>(portals.size());
        chdr.coarseGridRes = ZoneData::kGridRes;

        const uint64_t bTerrain = terrainVerts.size() * sizeof(PackedVertex) + terrainIndices.size() * sizeof(uint32_t);
        const uint64_t bProps   = propVerts.size() * sizeof(PackedVertex) + propIndices.size() * sizeof(uint32_t);
        const uint64_t bColBvh  = colliders.size() * sizeof(PropCollider) + bvhNodes.size() * sizeof(BvhNode);
        const uint64_t bNav     = navVerts.size() * sizeof(NavVertex) + navPolys.size() * sizeof(NavPoly);
        const uint64_t bEntPort = z.entities.size() * sizeof(WorldEntity) + portals.size() * sizeof(PackedPortal);
        const uint64_t realPayloadBytes = sizeof(ZoneChunkHeader) + bTerrain + bProps + bColBvh + bNav + bEntPort;
        if (realPayloadBytes > 0xFFFFFFFFULL) {
            return abortWrite();
        }
        chdr.payloadByteSize = static_cast<uint32_t>(realPayloadBytes);

        const uint64_t diskBytes = alignUp(realPayloadBytes, kAepakPageAlign);
        chunkBuf.assign(diskBytes, 0); // trailing alignment bytes (< 4096B) strictly zero

        size_t pos = 0;
        auto appendBytes = [&](const void* src, size_t n) {
            if (n > 0) {
                std::memcpy(chunkBuf.data() + pos, src, n);
                pos += n;
            }
        };
        appendBytes(&chdr, sizeof(chdr));
        appendBytes(terrainVerts.data(), terrainVerts.size() * sizeof(PackedVertex));
        appendBytes(terrainIndices.data(), terrainIndices.size() * sizeof(uint32_t));
        appendBytes(propVerts.data(), propVerts.size() * sizeof(PackedVertex));
        appendBytes(propIndices.data(), propIndices.size() * sizeof(uint32_t));
        appendBytes(colliders.data(), colliders.size() * sizeof(PropCollider));
        appendBytes(bvhNodes.data(), bvhNodes.size() * sizeof(BvhNode));
        appendBytes(navVerts.data(), navVerts.size() * sizeof(NavVertex));
        appendBytes(navPolys.data(), navPolys.size() * sizeof(NavPoly));
        appendBytes(z.entities.data(), z.entities.size() * sizeof(WorldEntity));
        appendBytes(portals.data(), portals.size() * sizeof(PackedPortal));

        uint64_t csum = fnv1a64(chunkBuf.data(), chunkBuf.size());
        if (!writeAllFd(fd, chunkBuf.data(), chunkBuf.size())) {
            return abortWrite();
        }

        rep.terrainMeshBytes += bTerrain;
        rep.propMeshBytes += bProps;
        rep.colliderBvhBytes += bColBvh;
        rep.navMeshBytes += bNav;
        rep.entityPortalBytes += bEntPort;
        rep.headerAndTocBytes += sizeof(ZoneChunkHeader);
        rep.alignmentPaddingBytes += (diskBytes - realPayloadBytes);

        AepakZoneTocEntry e{};
        e.zoneId = z.zoneId;
        e.archetype = static_cast<uint8_t>(z.archetype);
        e.hasApex = z.hasApex ? 1 : 0;
        e.entityCount = chdr.entityCount;
        e.fileOffset = cursor;
        e.diskBytes = diskBytes;
        e.realPayloadBytes = realPayloadBytes;
        e.payloadChecksum = csum;
        toc[i] = e;

        cursor += diskBytes;
    }

    AepakHeader hdr{};
    std::memcpy(hdr.magic, "AEPAK005", 8);
    hdr.version = kAepakVersion;
    hdr.zoneCount = static_cast<uint32_t>(world.zones.size());
    hdr.gridN = static_cast<uint32_t>(world.config.gridN);
    hdr.zoneSizeM = world.config.zoneSizeM;
    hdr.worldSeed = world.config.worldSeed;
    hdr.totalFileBytes = cursor;
    hdr.tocOffset = tocOffset;

    if (!pwriteAllFd(fd, &hdr, sizeof(hdr), 0)) {
        return abortWrite();
    }
    if (!pwriteAllFd(fd, toc.data(), tocBytes, tocOffset)) {
        return abortWrite();
    }

    if (!aepakSync(fd)) {
        return abortWrite();
    }
    if (!aepakClose(fd)) {
        std::remove(tmpPath.c_str());
        rep.ok = false;
        return rep;
    }
    if (std::rename(tmpPath.c_str(), outPath.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        rep.ok = false;
        return rep;
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.ok = true;
    rep.totalFileBytes = cursor;
    rep.totalMiB = static_cast<double>(cursor) / (1024.0 * 1024.0);
    rep.writeSec = std::chrono::duration<double>(t1 - t0).count();
    rep.writeBandwidthMBs = (rep.writeSec > 1e-6) ? (static_cast<double>(cursor) / 1e6 / rep.writeSec) : 0.0;
    rep.tocHash = hexU64(fnv1a64(toc.data(), toc.size() * sizeof(AepakZoneTocEntry)));
    uint64_t realTotal = rep.headerAndTocBytes + rep.terrainMeshBytes + rep.propMeshBytes +
                         rep.colliderBvhBytes + rep.navMeshBytes + rep.entityPortalBytes;
    rep.realPayloadPct = (cursor > 0) ? (100.0 * static_cast<double>(realTotal) / static_cast<double>(cursor)) : 0.0;
    return rep;
}

bool readAepakIndex(const std::string& path,
                    AepakHeader& outHeader,
                    std::vector<AepakZoneTocEntry>& outToc,
                    std::string& err,
                    bool requireFullFileSize) {
    AepakFile fd = aepakOpenRead(path);
    if (!aepakFileValid(fd)) {
        err = "Failed to open .aepak: " + path;
        return false;
    }
    uint64_t actualSize = 0;
    if (!aepakFileSize(fd, actualSize) || actualSize < sizeof(AepakHeader)) {
        (void)aepakClose(fd);
        err = "Failed to stat .aepak or file smaller than header";
        return false;
    }
    if (!preadAllFd(fd, &outHeader, sizeof(outHeader), 0)) {
        (void)aepakClose(fd);
        err = "Failed to read .aepak header";
        return false;
    }
    if (std::memcmp(outHeader.magic, "AEPAK005", 8) != 0 || outHeader.version != kAepakVersion) {
        (void)aepakClose(fd);
        err = "Invalid .aepak v5 magic/version";
        return false;
    }
    if (outHeader.zoneCount == 0 || outHeader.zoneCount > 65535u ||
        outHeader.gridN == 0 ||
        static_cast<uint64_t>(outHeader.gridN) * static_cast<uint64_t>(outHeader.gridN) != outHeader.zoneCount ||
        !std::isfinite(outHeader.zoneSizeM) || outHeader.zoneSizeM <= 0.0f) {
        (void)aepakClose(fd);
        err = "Invalid .aepak header zoneCount/gridN/zoneSizeM";
        return false;
    }
    if (outHeader.tocOffset < sizeof(AepakHeader) || (outHeader.tocOffset % kAepakPageAlign) != 0u) {
        (void)aepakClose(fd);
        err = "Invalid .aepak tocOffset alignment";
        return false;
    }
    const uint64_t tocBytes = static_cast<uint64_t>(outHeader.zoneCount) * sizeof(AepakZoneTocEntry);
    if (outHeader.tocOffset > actualSize || tocBytes > actualSize - outHeader.tocOffset) {
        (void)aepakClose(fd);
        err = "TOC range exceeds actual .aepak file size";
        return false;
    }
    if (outHeader.tocOffset > outHeader.totalFileBytes ||
        tocBytes > outHeader.totalFileBytes - outHeader.tocOffset) {
        (void)aepakClose(fd);
        err = "TOC range exceeds header totalFileBytes";
        return false;
    }
    if (requireFullFileSize && actualSize < outHeader.totalFileBytes) {
        (void)aepakClose(fd);
        err = "Actual .aepak file size is smaller than header totalFileBytes";
        return false;
    }

    std::vector<AepakZoneTocEntry> tmpToc(outHeader.zoneCount);
    if (!preadAllFd(fd, tmpToc.data(), tocBytes, outHeader.tocOffset)) {
        (void)aepakClose(fd);
        err = "Failed to read .aepak TOC";
        return false;
    }
    (void)aepakClose(fd);

    const uint64_t tocEnd = alignUp(outHeader.tocOffset + tocBytes, kAepakPageAlign);
    std::vector<uint8_t> seenIds(outHeader.zoneCount, 0);
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(tmpToc.size());

    for (const auto& e : tmpToc) {
        if (e.zoneId >= outHeader.zoneCount) {
            err = "TOC entry zoneId out of [0, zoneCount) range";
            return false;
        }
        if (seenIds[e.zoneId] != 0) {
            err = "Duplicate zoneId in .aepak TOC";
            return false;
        }
        seenIds[e.zoneId] = 1;
        if (e.fileOffset < tocEnd || (e.fileOffset % kAepakPageAlign) != 0u ||
            e.diskBytes < kAepakPageAlign || (e.diskBytes % kAepakPageAlign) != 0u ||
            e.realPayloadBytes < sizeof(ZoneChunkHeader) || e.realPayloadBytes > e.diskBytes ||
            e.fileOffset > outHeader.totalFileBytes ||
            e.diskBytes > outHeader.totalFileBytes - e.fileOffset) {
            err = "TOC entry has invalid alignment, payload size, or out-of-bounds span";
            return false;
        }
        if (requireFullFileSize &&
            (e.fileOffset > actualSize || e.diskBytes > actualSize - e.fileOffset)) {
            err = "TOC entry span exceeds actual on-disk file size";
            return false;
        }
        spans.emplace_back(e.fileOffset, e.fileOffset + e.diskBytes);
    }

    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            err = "Overlapping chunk spans in .aepak TOC";
            return false;
        }
    }

    outToc = std::move(tmpToc);
    return true;
}

bool decodeZoneChunk(const uint8_t* raw,
                     size_t rawSize,
                     uint16_t expectedZoneId,
                     uint32_t expectedEntityCount,
                     DecodedZonePayload& out,
                     std::string& err) {
    if (!raw || rawSize < sizeof(ZoneChunkHeader)) {
        err = "Chunk buffer smaller than ZoneChunkHeader";
        return false;
    }

    ZoneChunkHeader chdr;
    std::memcpy(&chdr, raw, sizeof(ZoneChunkHeader));

    if (std::memcmp(chdr.magic, "AEZN0002", 8) != 0 || chdr.version != kZoneChunkVersion) {
        err = "Invalid ZoneChunkHeader magic/version (expected AEZN0002 v2)";
        return false;
    }
    if (chdr.zoneId != expectedZoneId) {
        err = "ZoneChunkHeader zoneId mismatch";
        return false;
    }
    if (chdr.entityCount != expectedEntityCount) {
        err = "ZoneChunkHeader entityCount mismatch vs TOC";
        return false;
    }
    if (!std::isfinite(chdr.sizeM) || chdr.sizeM <= 0.0f ||
        !std::isfinite(chdr.originX) || !std::isfinite(chdr.originZ)) {
        err = "Invalid ZoneChunkHeader origin or sizeM";
        return false;
    }
    const uint64_t expectedTerrainVerts =
        static_cast<uint64_t>(chdr.terrainGridRes) * static_cast<uint64_t>(chdr.terrainGridRes);
    if (chdr.terrainGridRes < 2u || static_cast<uint64_t>(chdr.terrainVertexCount) != expectedTerrainVerts) {
        err = "Invalid terrainGridRes / terrainVertexCount";
        return false;
    }
    const uint64_t navVertSide = static_cast<uint64_t>(chdr.navGridRes) + 1ULL;
    const uint64_t expectedNavVerts = navVertSide * navVertSide;
    if (chdr.navGridRes < 1u || static_cast<uint64_t>(chdr.navVertexCount) != expectedNavVerts) {
        err = "Invalid navGridRes / navVertexCount";
        return false;
    }

    // Overflow-safe exact byte-budget check
    uint64_t expectedBytes = sizeof(ZoneChunkHeader);
    expectedBytes += uint64_t(chdr.terrainVertexCount) * sizeof(PackedVertex);
    expectedBytes += uint64_t(chdr.terrainIndexCount) * sizeof(uint32_t);
    expectedBytes += uint64_t(chdr.propVertexCount) * sizeof(PackedVertex);
    expectedBytes += uint64_t(chdr.propIndexCount) * sizeof(uint32_t);
    expectedBytes += uint64_t(chdr.colliderCount) * sizeof(PropCollider);
    expectedBytes += uint64_t(chdr.bvhNodeCount) * sizeof(BvhNode);
    expectedBytes += uint64_t(chdr.navVertexCount) * sizeof(NavVertex);
    expectedBytes += uint64_t(chdr.navPolyCount) * sizeof(NavPoly);
    expectedBytes += uint64_t(chdr.entityCount) * sizeof(WorldEntity);
    expectedBytes += uint64_t(chdr.portalCount) * sizeof(PackedPortal);

    if (expectedBytes != chdr.payloadByteSize || expectedBytes > rawSize) {
        err = "Chunk payload byte size mismatch or truncated section";
        return false;
    }

    out.zoneId = chdr.zoneId;
    out.gx = chdr.gx;
    out.gz = chdr.gz;
    out.archetype = static_cast<ZoneArchetype>(chdr.archetype);
    out.hasApex = (chdr.hasApex != 0);
    out.zoneSeed = chdr.zoneSeed;
    out.originX = chdr.originX;
    out.originZ = chdr.originZ;
    out.sizeM = chdr.sizeM;
    out.centerX = chdr.originX + 0.5f * chdr.sizeM;
    out.centerZ = chdr.originZ + 0.5f * chdr.sizeM;
    out.terrainGridRes = chdr.terrainGridRes;
    out.navGridRes = chdr.navGridRes;

    size_t pos = sizeof(ZoneChunkHeader);
    auto readVec = [&]<typename T>(std::vector<T>& dst, uint32_t count, bool variableSize) {
        if (variableSize && dst.capacity() < count) {
            const size_t grown = std::max<size_t>(
                static_cast<size_t>(count) + static_cast<size_t>(count) / 2u + 16u,
                dst.capacity() * 2u);
            dst.reserve(grown);
        }
        dst.resize(count);
        size_t nBytes = static_cast<size_t>(count) * sizeof(T);
        if (nBytes > 0) {
            std::memcpy(dst.data(), raw + pos, nBytes);
            pos += nBytes;
        }
    };

    readVec(out.terrainVertices, chdr.terrainVertexCount, false);
    readVec(out.terrainIndices, chdr.terrainIndexCount, false);
    readVec(out.propVertices, chdr.propVertexCount, true);
    readVec(out.propIndices, chdr.propIndexCount, true);
    readVec(out.colliders, chdr.colliderCount, true);
    readVec(out.bvhNodes, chdr.bvhNodeCount, true);
    readVec(out.navVertices, chdr.navVertexCount, true);
    readVec(out.navPolys, chdr.navPolyCount, true);
    readVec(out.entities, chdr.entityCount, true);
    readVec(out.portals, chdr.portalCount, true);

    // Structural integrity validation over decoded geometry, BVH, and NavMesh indices
    for (uint32_t idx : out.terrainIndices) {
        if (idx >= chdr.terrainVertexCount) {
            err = "Terrain triangle index out of bounds";
            return false;
        }
    }
    for (uint32_t idx : out.propIndices) {
        if (idx >= chdr.propVertexCount) {
            err = "Prop triangle index out of bounds";
            return false;
        }
    }
    for (const auto& np : out.navPolys) {
        for (int k = 0; k < 4; ++k) {
            if (np.verts[k] >= chdr.navVertexCount) {
                err = "NavPoly vertex index out of bounds";
                return false;
            }
            if (np.neighbors[k] < -1 || np.neighbors[k] >= static_cast<int32_t>(chdr.navPolyCount)) {
                err = "NavPoly neighbor index out of bounds";
                return false;
            }
        }
    }
    for (const auto& node : out.bvhNodes) {
        if (node.rightOrCount > 0) {
            if (node.leftOrFirst < 0 ||
                static_cast<uint64_t>(node.leftOrFirst) + static_cast<uint64_t>(node.rightOrCount) > chdr.colliderCount) {
                err = "BVH leaf collider range out of bounds";
                return false;
            }
        } else {
            if (node.rightOrCount == std::numeric_limits<int32_t>::min()) {
                err = "BVH internal right child index overflow";
                return false;
            }
            int32_t r = -(node.rightOrCount + 1);
            if (node.leftOrFirst < 0 || static_cast<uint32_t>(node.leftOrFirst) >= chdr.bvhNodeCount ||
                r < 0 || static_cast<uint32_t>(r) >= chdr.bvhNodeCount) {
                err = "BVH internal child index out of bounds";
                return false;
            }
        }
    }
    // Validate BVH is a rooted acyclic binary tree whose depth fits within the 64-entry traversal stack.
    if (!out.bvhNodes.empty()) {
        constexpr int kMaxBvhDepth = 64;
        std::vector<uint8_t> visited(out.bvhNodes.size(), 0);
        struct StackFrame { int32_t idx; int depth; };
        std::vector<StackFrame> stk;
        stk.reserve(kMaxBvhDepth);
        stk.push_back({0, 1});
        while (!stk.empty()) {
            const StackFrame cur = stk.back();
            stk.pop_back();
            if (cur.depth > kMaxBvhDepth) {
                err = "BVH depth exceeds maximum traversal stack capacity (64)";
                return false;
            }
            if (visited[static_cast<size_t>(cur.idx)] != 0) {
                err = "BVH contains a cycle or shared non-tree node";
                return false;
            }
            visited[static_cast<size_t>(cur.idx)] = 1;
            const auto& node = out.bvhNodes[static_cast<size_t>(cur.idx)];
            if (node.rightOrCount <= 0) {
                const int32_t l = node.leftOrFirst;
                const int32_t r = -(node.rightOrCount + 1);
                if (l == cur.idx || r == cur.idx || l == r) {
                    err = "BVH self-loop or duplicate child detected";
                    return false;
                }
                stk.push_back({r, cur.depth + 1});
                stk.push_back({l, cur.depth + 1});
            }
        }
    }

    // Build live SpatialHash strictly from disk-decoded entities!
    out.spatialHash.build(out.entities);
    return true;
}

} // namespace ae::world
