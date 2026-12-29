#include "ae/world/spatial_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace ae::world {

namespace {

inline bool toCellCoord(double v, double invCell, int& outCell) noexcept {
    if (!std::isfinite(v) || !std::isfinite(invCell) || invCell <= 0.0) return false;
    const double scaled = std::floor(v * invCell);
    if (!std::isfinite(scaled) || scaled < -2147483000.0 || scaled > 2147483000.0) return false;
    outCell = static_cast<int>(scaled);
    return true;
}

} // namespace

// --- Deterministic Sorted-Bucket SpatialHash ---

SpatialHash::SpatialHash(float cellSize) {
    if (std::isfinite(cellSize) && cellSize > 0.0f) {
        valid_    = true;
        cellSize_ = cellSize;
        invCell_  = 1.0 / static_cast<double>(cellSize);
    } else {
        valid_    = false;
        cellSize_ = 0.0f;
        invCell_  = 0.0;
    }
}

void SpatialHash::build(const std::vector<WorldEntity>& ents) {
    sortedEntries_.clear();
    buckets_.clear();
    if (!valid_) return;
    if (sortedEntries_.capacity() < ents.size()) {
        sortedEntries_.reserve(std::max<size_t>(
            ents.size() + ents.size() / 2u + 16u,
            sortedEntries_.capacity() * 2u));
    }
    for (uint32_t i = 0; i < ents.size(); ++i) {
        int cx = 0, cz = 0;
        if (!toCellCoord(static_cast<double>(ents[i].x), invCell_, cx) ||
            !toCellCoord(static_cast<double>(ents[i].z), invCell_, cz)) {
            continue;
        }
        sortedEntries_.emplace_back(packKey(cx, cz), i);
    }
    std::sort(sortedEntries_.begin(), sortedEntries_.end(),
              [](const auto& a, const auto& b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });

    uint32_t n = static_cast<uint32_t>(sortedEntries_.size());
    uint32_t i = 0;
    while (i < n) {
        uint64_t key = sortedEntries_[i].first;
        uint32_t j = i + 1;
        while (j < n && sortedEntries_[j].first == key) ++j;
        buckets_.push_back({key, i, j});
        i = j;
    }
}

void SpatialHash::queryRadius(const std::vector<WorldEntity>& ents, float qx, float qz, float r,
                              std::vector<uint32_t>& out) const {
    out.clear();
    if (!valid_ || !std::isfinite(qx) || !std::isfinite(qz) || !std::isfinite(r) || r < 0.0f) return;
    int minX = 0, maxX = 0, minZ = 0, maxZ = 0;
    if (!toCellCoord(static_cast<double>(qx) - static_cast<double>(r), invCell_, minX) ||
        !toCellCoord(static_cast<double>(qx) + static_cast<double>(r), invCell_, maxX) ||
        !toCellCoord(static_cast<double>(qz) - static_cast<double>(r), invCell_, minZ) ||
        !toCellCoord(static_cast<double>(qz) + static_cast<double>(r), invCell_, maxZ)) {
        return;
    }
    const float r2 = r * r;

    for (int cz = minZ; cz <= maxZ; ++cz) {
        for (int cx = minX; cx <= maxX; ++cx) {
            uint64_t key = packKey(cx, cz);
            auto it = std::lower_bound(buckets_.begin(), buckets_.end(), key,
                                       [](const BucketRange& b, uint64_t k) { return b.key < k; });
            if (it == buckets_.end() || it->key != key) continue;
            for (uint32_t p = it->begin; p < it->end; ++p) {
                uint32_t idx = sortedEntries_[p].second;
                if (idx >= ents.size()) continue;
                float dx = ents[idx].x - qx;
                float dz = ents[idx].z - qz;
                if (dx * dx + dz * dz <= r2) out.push_back(idx);
            }
        }
    }
}

uint64_t SpatialHash::estimatedBytes() const {
    return sortedEntries_.size() * sizeof(std::pair<uint64_t, uint32_t>) +
           buckets_.size() * sizeof(BucketRange);
}

// --- Deterministic Hierarchical Quadtree ---

void Quadtree::build(const std::vector<WorldEntity>& ents, float spanM) {
    nodes_.clear();
    nodes_.reserve(2048);
    nodes_.push_back({0.0f, 0.0f, spanM, spanM, {-1, -1, -1, -1}, {}});
    for (uint32_t i = 0; i < ents.size(); ++i) {
        insert(0, i, ents, 0);
    }
}

int Quadtree::quadrant(const Node& n, float x, float z) const {
    float mx = 0.5f * (n.x0 + n.x1);
    float mz = 0.5f * (n.z0 + n.z1);
    return (x >= mx ? 1 : 0) | (z >= mz ? 2 : 0);
}

void Quadtree::split(int nodeIdx, const std::vector<WorldEntity>& ents, int depth) {
    float x0 = nodes_[nodeIdx].x0, z0 = nodes_[nodeIdx].z0;
    float x1 = nodes_[nodeIdx].x1, z1 = nodes_[nodeIdx].z1;
    float mx = 0.5f * (x0 + x1), mz = 0.5f * (z0 + z1);
    int base = static_cast<int>(nodes_.size());
    nodes_.push_back({x0, z0, mx, mz, {-1, -1, -1, -1}, {}});
    nodes_.push_back({mx, z0, x1, mz, {-1, -1, -1, -1}, {}});
    nodes_.push_back({x0, mz, mx, z1, {-1, -1, -1, -1}, {}});
    nodes_.push_back({mx, mz, x1, z1, {-1, -1, -1, -1}, {}});
    for (int c = 0; c < 4; ++c) nodes_[nodeIdx].child[c] = base + c;

    auto oldItems = std::move(nodes_[nodeIdx].items);
    nodes_[nodeIdx].items.clear();
    for (uint32_t idx : oldItems) {
        int q = quadrant(nodes_[nodeIdx], ents[idx].x, ents[idx].z);
        insert(nodes_[nodeIdx].child[q], idx, ents, depth + 1);
    }
}

void Quadtree::insert(int nodeIdx, uint32_t entIdx, const std::vector<WorldEntity>& ents, int depth) {
    if (nodes_[nodeIdx].child[0] == -1) {
        nodes_[nodeIdx].items.push_back(entIdx);
        if (nodes_[nodeIdx].items.size() > kSplitThreshold && depth < kMaxDepth) {
            split(nodeIdx, ents, depth);
        }
        return;
    }
    int q = quadrant(nodes_[nodeIdx], ents[entIdx].x, ents[entIdx].z);
    insert(nodes_[nodeIdx].child[q], entIdx, ents, depth + 1);
}

void Quadtree::queryNode(int nodeIdx, const std::vector<WorldEntity>& ents,
                         float qx, float qz, float r2, std::vector<uint32_t>& out) const {
    const auto& n = nodes_[nodeIdx];
    float cx = clampf(qx, n.x0, n.x1);
    float cz = clampf(qz, n.z0, n.z1);
    float dx = qx - cx, dz = qz - cz;
    if (dx * dx + dz * dz > r2) return;

    for (uint32_t idx : n.items) {
        float ex = ents[idx].x - qx;
        float ez = ents[idx].z - qz;
        if (ex * ex + ez * ez <= r2) out.push_back(idx);
    }
    if (n.child[0] != -1) {
        for (int c = 0; c < 4; ++c) {
            queryNode(n.child[c], ents, qx, qz, r2, out);
        }
    }
}

void Quadtree::queryRadius(const std::vector<WorldEntity>& ents, float qx, float qz, float r,
                           std::vector<uint32_t>& out) const {
    out.clear();
    queryNode(0, ents, qx, qz, r * r, out);
}

SpatialParityReport benchmarkSpatialHashVsQuadtree(const GeneratedWorld& world, int queries) {
    SpatialParityReport rep;
    rep.entityCount = static_cast<int>(world.allEntities.size());
    rep.queriesTested = queries;

    float spanM = static_cast<float>(world.config.gridN) * world.config.zoneSizeM;
    SpatialHash sh(20.0f);
    sh.build(world.allEntities);
    Quadtree qt;
    qt.build(world.allEntities, spanM);

    SplitMix64 rng(world.config.worldSeed ^ 0xABCDEF1234567890ULL);
    std::vector<double> shUs, qtUs;
    shUs.reserve(queries);
    qtUs.reserve(queries);
    std::vector<uint32_t> outSh, outQt;
    outSh.reserve(256);
    outQt.reserve(256);

    for (int i = 0; i < queries; ++i) {
        float qx = rng.range(0.0f, spanM);
        float qz = rng.range(0.0f, spanM);
        float r = rng.range(12.0f, 45.0f);

        auto t0 = std::chrono::steady_clock::now();
        sh.queryRadius(world.allEntities, qx, qz, r, outSh);
        auto t1 = std::chrono::steady_clock::now();
        qt.queryRadius(world.allEntities, qx, qz, r, outQt);
        auto t2 = std::chrono::steady_clock::now();

        shUs.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        qtUs.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());

        std::sort(outSh.begin(), outSh.end());
        std::sort(outQt.begin(), outQt.end());
        if (outSh != outQt) ++rep.parityMismatches;
    }

    rep.spatialHashMedianUs = percentile(shUs, 0.50);
    rep.spatialHashP95Us = percentile(shUs, 0.95);
    rep.quadtreeMedianUs = percentile(qtUs, 0.50);
    rep.quadtreeP95Us = percentile(qtUs, 0.95);
    rep.pass100PctParity = (rep.parityMismatches == 0);
    return rep;
}

} // namespace ae::world
