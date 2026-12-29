#pragma once

#include "ae/world/world_gen.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::world {

// Deterministic Spatial Hash (O(1) cell lookup)
class SpatialHash {
public:
    explicit SpatialHash(float cellSize = 20.0f);
    bool isValid() const noexcept { return valid_; }
    float cellSize() const noexcept { return cellSize_; }
    void build(const std::vector<WorldEntity>& ents);
    void queryRadius(const std::vector<WorldEntity>& ents, float qx, float qz, float r,
                     std::vector<uint32_t>& out) const;
    uint64_t estimatedBytes() const;

private:
    static uint64_t packKey(int x, int z) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) | static_cast<uint32_t>(z);
    }
    bool   valid_    = true;
    float  cellSize_ = 20.0f;
    double invCell_  = 0.05;
    std::vector<std::pair<uint64_t, uint32_t>> sortedEntries_;
    struct BucketRange { uint64_t key; uint32_t begin; uint32_t end; };
    std::vector<BucketRange> buckets_;
};

// Deterministic Hierarchical Quadtree (strict 100% query parity with SpatialHash)
class Quadtree {
public:
    struct Node {
        float x0 = 0.0f, z0 = 0.0f, x1 = 0.0f, z1 = 0.0f;
        int child[4] = {-1, -1, -1, -1};
        std::vector<uint32_t> items;
    };

    void build(const std::vector<WorldEntity>& ents, float spanM);
    void queryRadius(const std::vector<WorldEntity>& ents, float qx, float qz, float r,
                     std::vector<uint32_t>& out) const;

private:
    static constexpr int kMaxDepth = 7;
    static constexpr size_t kSplitThreshold = 20;
    std::vector<Node> nodes_;

    void insert(int nodeIdx, uint32_t entIdx, const std::vector<WorldEntity>& ents, int depth);
    int quadrant(const Node& n, float x, float z) const;
    void split(int nodeIdx, const std::vector<WorldEntity>& ents, int depth);
    void queryNode(int nodeIdx, const std::vector<WorldEntity>& ents,
                   float qx, float qz, float r2, std::vector<uint32_t>& out) const;
};

struct SpatialParityReport {
    int entityCount = 0;
    int queriesTested = 2000;
    int parityMismatches = 0;
    bool pass100PctParity = false;
    double spatialHashMedianUs = 0.0;
    double spatialHashP95Us = 0.0;
    double quadtreeMedianUs = 0.0;
    double quadtreeP95Us = 0.0;
};

SpatialParityReport benchmarkSpatialHashVsQuadtree(const GeneratedWorld& world, int queries = 2000);

} // namespace ae::world
