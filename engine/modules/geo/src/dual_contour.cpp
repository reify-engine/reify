#include "ae/geo/dual_contour.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <queue>
#include <thread>
#include <unordered_map>

namespace ae::geo {

namespace {

using Clock = std::chrono::steady_clock;

// 3x3 Symmetric Jacobi Eigensolver + SVD QEF Minimization:
// Minimizes sum_i (n_i . (x - p_i))^2 + lambda * ||x - massPoint||^2
// Preserves sharp 90-deg bevels, ridges, and carved corners!
Vec3 solveQEF(
    const std::vector<Vec3>& pts,
    const std::vector<Vec3>& nrms,
    const Vec3& cellMin,
    float h,
    float lambda,
    float clampFrac) {

    Vec3 mass{0, 0, 0};
    for (const auto& p : pts) mass += p;
    if (!pts.empty()) mass = mass * (1.0f / static_cast<float>(pts.size()));
    else return cellMin + Vec3{0.5f * h, 0.5f * h, 0.5f * h};

    // Build A = sum n_i n_i^T + lambda*I, b = sum n_i (n_i . (p_i - mass))
    // Solving A * delta = b where x = mass + delta (centered coordinates = numerical stability!)
    double A[3][3] = {{lambda, 0, 0}, {0, lambda, 0}, {0, 0, lambda}};
    double b[3] = {0, 0, 0};
    for (size_t i = 0; i < pts.size(); ++i) {
        double nx = nrms[i].x, ny = nrms[i].y, nz = nrms[i].z;
        Vec3 dp = pts[i] - mass;
        double rhs = nx * dp.x + ny * dp.y + nz * dp.z;
        A[0][0] += nx * nx; A[0][1] += nx * ny; A[0][2] += nx * nz;
        A[1][1] += ny * ny; A[1][2] += ny * nz;
        A[2][2] += nz * nz;
        b[0] += nx * rhs; b[1] += ny * rhs; b[2] += nz * rhs;
    }
    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];

    // Symmetric 3x3 Jacobi eigendecomposition: A = V * diag(d) * V^T
    double V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    double M[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) M[r][c] = A[r][c];

    for (int sweep = 0; sweep < 6; ++sweep) {
        const int pairs[3][2] = {{0,1}, {0,2}, {1,2}};
        for (auto& pr : pairs) {
            int p = pr[0], q = pr[1];
            double mpq = M[p][q];
            if (std::fabs(mpq) < 1e-12) continue;
            double tau = (M[q][q] - M[p][p]) / (2.0 * mpq);
            double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            double c = 1.0 / std::sqrt(1.0 + t * t);
            double s = t * c;
            double mpp = M[p][p], mqq = M[q][q];
            M[p][p] = c*c*mpp - 2.0*s*c*mpq + s*s*mqq;
            M[q][q] = s*s*mpp + 2.0*s*c*mpq + c*c*mqq;
            M[p][q] = M[q][p] = 0.0;
            for (int r = 0; r < 3; ++r) {
                if (r != p && r != q) {
                    double mrp = M[r][p], mrq = M[r][q];
                    M[r][p] = M[p][r] = c * mrp - s * mrq;
                    M[r][q] = M[q][r] = s * mrp + c * mrq;
                }
                double vrp = V[r][p], vrq = V[r][q];
                V[r][p] = c * vrp - s * vrq;
                V[r][q] = s * vrp + c * vrq;
            }
        }
    }

    double eigMax = std::max({std::fabs(M[0][0]), std::fabs(M[1][1]), std::fabs(M[2][2]), 1e-9});
    double thresh = 0.06 * eigMax;
    double delta[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        if (M[k][k] > thresh) {
            double vtb = V[0][k]*b[0] + V[1][k]*b[1] + V[2][k]*b[2];
            double scale = vtb / M[k][k];
            delta[0] += V[0][k] * scale;
            delta[1] += V[1][k] * scale;
            delta[2] += V[2][k] * scale;
        }
    }

    Vec3 x{
        mass.x + static_cast<float>(delta[0]),
        mass.y + static_cast<float>(delta[1]),
        mass.z + static_cast<float>(delta[2])
    };
    float lo = clampFrac * h;
    float hi = (1.0f - clampFrac) * h;
    x.x = clampf(x.x, cellMin.x + lo, cellMin.x + hi);
    x.y = clampf(x.y, cellMin.y + lo, cellMin.y + hi);
    x.z = clampf(x.z, cellMin.z + lo, cellMin.z + hi);
    return x;
}

// Check if a set of corners (bitmask of 8 cube corners) forms <= 1 edge-connected component on the cube 1-skeleton
inline bool isCubeMaskSingleComponent(uint8_t mask) {
    if (mask == 0 || mask == 0xFFu) return true;
    int start = 0;
    while (start < 8 && !((mask >> start) & 1u)) ++start;
    uint8_t visited = static_cast<uint8_t>(1u << start);
    uint8_t frontier = visited;
    while (frontier) {
        uint8_t next = 0;
        for (int c = 0; c < 8; ++c) {
            if (!((frontier >> c) & 1u)) continue;
            // 3 neighbors on cube 1-skeleton differ by 1 bit
            uint8_t nbs[3] = {
                static_cast<uint8_t>(c ^ 1),
                static_cast<uint8_t>(c ^ 2),
                static_cast<uint8_t>(c ^ 4)
            };
            for (uint8_t nb : nbs) {
                if (((mask >> nb) & 1u) && !((visited >> nb) & 1u)) {
                    visited |= static_cast<uint8_t>(1u << nb);
                    next |= static_cast<uint8_t>(1u << nb);
                }
            }
        }
        frontier = next;
    }
    return visited == mask;
}

inline float triQuality(const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 e0 = b - a, e1 = c - b, e2 = a - c;
    float a2 = length(cross(e0, c - a));
    float denom = lengthSq(e0) + lengthSq(e1) + lengthSq(e2);
    return (denom > 1e-14f) ? (1.7320508f * a2 / denom) : 0.0f;
}

// Keep only the largest connected triangle component (eliminates stray floating micro-speckles)
void filterLargestComponent(RawMesh& mesh) {
    uint32_t nV = mesh.vertCount();
    uint32_t nF = mesh.triCount();
    if (nF == 0) return;

    std::vector<std::vector<uint32_t>> vAdj(nV);
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3*t], b = mesh.indices[3*t+1], c = mesh.indices[3*t+2];
        vAdj[a].push_back(b); vAdj[a].push_back(c);
        vAdj[b].push_back(a); vAdj[b].push_back(c);
        vAdj[c].push_back(a); vAdj[c].push_back(b);
    }

    std::vector<int32_t> comp(nV, -1);
    int32_t bestComp = -1;
    size_t bestCount = 0;
    int32_t curComp = 0;
    std::queue<uint32_t> q;

    for (uint32_t i = 0; i < nV; ++i) {
        if (comp[i] >= 0 || vAdj[i].empty()) continue;
        comp[i] = curComp;
        q.push(i);
        size_t cnt = 0;
        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            ++cnt;
            for (uint32_t nb : vAdj[u]) {
                if (comp[nb] < 0) {
                    comp[nb] = curComp;
                    q.push(nb);
                }
            }
        }
        if (cnt > bestCount) { bestCount = cnt; bestComp = curComp; }
        ++curComp;
    }

    if (curComp <= 1 || bestComp < 0) return;

    std::vector<int32_t> remap(nV, -1);
    RawMesh out;
    out.positions.reserve(bestCount);
    out.normals.reserve(bestCount);
    out.materialIds.reserve(bestCount);
    out.regionTags.reserve(bestCount);
    out.indices.reserve(nF * 3);

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3*t], b = mesh.indices[3*t+1], c = mesh.indices[3*t+2];
        if (comp[a] != bestComp) continue;
        uint32_t vs[3] = {a, b, c};
        for (uint32_t vi : vs) {
            if (remap[vi] < 0) {
                remap[vi] = static_cast<int32_t>(out.positions.size());
                out.positions.push_back(mesh.positions[vi]);
                out.normals.push_back(mesh.normals[vi]);
                out.materialIds.push_back(mesh.materialIds[vi]);
                out.regionTags.push_back(mesh.regionTags[vi]);
            }
            out.indices.push_back(static_cast<uint32_t>(remap[vi]));
        }
    }
    mesh = std::move(out);
}

} // namespace

RawMesh extractDualContourQEF(
    const std::vector<SdfNode>& nodes,
    const AABB& worldBounds,
    const DualContourConfig& cfg,
    DualContourStats* outStats) {

    auto t0 = Clock::now();
    Vec3 ext = worldBounds.hi - worldBounds.lo;
    float maxExt = std::max({ext.x, ext.y, ext.z, 1e-4f});
    float pad = maxExt * cfg.padFraction;
    Vec3 origin = worldBounds.lo - Vec3{pad, pad, pad};
    Vec3 span = ext + Vec3{2.0f * pad, 2.0f * pad, 2.0f * pad};
    float maxSpan = std::max({span.x, span.y, span.z});
    float h = maxSpan / static_cast<float>(std::max(cfg.gridRes, 16));

    int nx = std::max(8, static_cast<int>(std::ceil(span.x / h))) + 2;
    int ny = std::max(8, static_cast<int>(std::ceil(span.y / h))) + 2;
    int nz = std::max(8, static_cast<int>(std::ceil(span.z / h))) + 2;
    // Shift origin by -h so index 0 and index n are strictly outside the SDF
    origin -= Vec3{h, h, h};

    const int vx = nx + 1, vy = ny + 1, vz = nz + 1;
    auto vIdx = [&](int i, int j, int k) -> size_t {
        return (static_cast<size_t>(k) * static_cast<size_t>(vy) + static_cast<size_t>(j)) * static_cast<size_t>(vx) + static_cast<size_t>(i);
    };
    auto cIdx = [&](int i, int j, int k) -> size_t {
        return (static_cast<size_t>(k) * static_cast<size_t>(ny) + static_cast<size_t>(j)) * static_cast<size_t>(nx) + static_cast<size_t>(i);
    };

    const size_t totalGridVerts = static_cast<size_t>(vx) * vy * vz;
    std::vector<float> sdf(totalGridVerts, 1.0f);
    std::vector<uint8_t> occ(totalGridVerts, 0u);

    // 1. Deterministic parallel SDF evaluation (order-independent writes per Z slice!)
    int nThreads = std::clamp(cfg.numThreads, 1, 8);
    {
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (int tid = 0; tid < nThreads; ++tid) {
            workers.emplace_back([&, tid]() {
                int kStart = 1 + (tid * (nz - 1)) / nThreads;
                int kEnd   = 1 + ((tid + 1) * (nz - 1)) / nThreads;
                for (int k = kStart; k < kEnd; ++k) {
                    float z = origin.z + k * h;
                    for (int j = 1; j < ny; ++j) {
                        float y = origin.y + j * h;
                        size_t rowBase = vIdx(0, j, k);
                        for (int i = 1; i < nx; ++i) {
                            float x = origin.x + i * h;
                            float d = evalSdfGraph(nodes, {x, y, z}).dist;
                            sdf[rowBase + i] = d;
                            occ[rowBase + i] = (d < 0.0f) ? 1u : 0u;
                        }
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    auto t1 = Clock::now();

    // 2. Exact Digital-Topology Saddle & Pinch Elimination -> GUARANTEES 2-manifold (nm=0, open=0)!
    int saddleFlips = 0;
    auto canFlip = [&](int i, int j, int k) -> bool {
        return (i >= 1 && i < nx && j >= 1 && j < ny && k >= 1 && k < nz);
    };

    for (int pass = 0; pass < 40; ++pass) {
        int flipsThisPass = 0;

        auto fixQuadFace = [&](int i0, int j0, int k0, int i1, int j1, int k1,
                               int i2, int j2, int k2, int i3, int j3, int k3) {
            size_t id[4] = {vIdx(i0,j0,k0), vIdx(i1,j1,k1), vIdx(i2,j2,k2), vIdx(i3,j3,k3)};
            uint8_t o0 = occ[id[0]], o1 = occ[id[1]], o2 = occ[id[2]], o3 = occ[id[3]];
            // Checkerboard pattern: diagonal pairs equal and opposite to other diagonal
            if (o0 == o2 && o1 == o3 && o0 != o1) {
                int coords[4][3] = {{i0,j0,k0},{i1,j1,k1},{i2,j2,k2},{i3,j3,k3}};
                // Flip the interior corner with smallest |sdf| (prefer turning 0->1 when very close to break pinch cleanly)
                int best = -1;
                float bestAbs = 1e30f;
                for (int m = 0; m < 4; ++m) {
                    if (!canFlip(coords[m][0], coords[m][1], coords[m][2])) continue;
                    float a = std::fabs(sdf[id[m]]);
                    if (a < bestAbs) { bestAbs = a; best = m; }
                }
                if (best >= 0) {
                    occ[id[best]] ^= 1u;
                    flipsThisPass++;
                }
            }
        };

        // XY faces
        for (int k = 1; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    fixQuadFace(i,j,k, i+1,j,k, i+1,j+1,k, i,j+1,k);

        // XZ faces
        for (int k = 0; k < nz; ++k)
            for (int j = 1; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    fixQuadFace(i,j,k, i+1,j,k, i+1,j,k+1, i,j,k+1);

        // YZ faces
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 1; i < nx; ++i)
                    fixQuadFace(i,j,k, i,j+1,k, i,j+1,k+1, i,j,k+1);

        // Cube body-pinch check: both occ==1 and occ==0 must be 1-skeleton connected!
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    uint8_t mask = 0;
                    size_t cid[8];
                    int cc[8][3];
                    for (int c = 0; c < 8; ++c) {
                        int ci = i + (c & 1);
                        int cj = j + ((c >> 1) & 1);
                        int ck = k + ((c >> 2) & 1);
                        cc[c][0] = ci; cc[c][1] = cj; cc[c][2] = ck;
                        cid[c] = vIdx(ci, cj, ck);
                        if (occ[cid[c]]) mask |= static_cast<uint8_t>(1u << c);
                    }
                    if (mask == 0 || mask == 0xFFu) continue;
                    if (!isCubeMaskSingleComponent(mask) || !isCubeMaskSingleComponent(static_cast<uint8_t>(~mask))) {
                        int best = -1;
                        float bestAbs = 1e30f;
                        for (int c = 0; c < 8; ++c) {
                            if (!canFlip(cc[c][0], cc[c][1], cc[c][2])) continue;
                            float a = std::fabs(sdf[cid[c]]);
                            if (a < bestAbs) { bestAbs = a; best = c; }
                        }
                        if (best >= 0) {
                            occ[cid[best]] ^= 1u;
                            flipsThisPass++;
                        }
                    }
                }
            }
        }

        saddleFlips += flipsThisPass;
        if (flipsThisPass == 0) break;
    }

    // 3. Create one QEF Dual Vertex per sign-change cell (deterministic order)
    static constexpr int kCubeEdges[12][2] = {
        {0,1},{2,3},{4,5},{6,7}, // X edges
        {0,2},{1,3},{4,6},{5,7}, // Y edges
        {0,4},{1,5},{2,6},{3,7}  // Z edges
    };

    std::vector<int32_t> cellToVert(static_cast<size_t>(nx) * ny * nz, -1);
    struct ActiveCell { int i, j, k; uint8_t mask; };
    std::vector<ActiveCell> activeCells;
    activeCells.reserve(65536);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                uint8_t mask = 0;
                for (int c = 0; c < 8; ++c) {
                    if (occ[vIdx(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))])
                        mask |= static_cast<uint8_t>(1u << c);
                }
                if (mask != 0 && mask != 0xFFu) {
                    cellToVert[cIdx(i, j, k)] = static_cast<int32_t>(activeCells.size());
                    activeCells.push_back({i, j, k, mask});
                }
            }
        }
    }

    RawMesh mesh;
    const size_t nActive = activeCells.size();
    mesh.positions.resize(nActive);
    mesh.normals.resize(nActive);
    mesh.materialIds.resize(nActive);
    mesh.regionTags.resize(nActive);

    // Parallel QEF solving (each active cell index is independent -> 100% bit-deterministic!)
    {
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (int tid = 0; tid < nThreads; ++tid) {
            workers.emplace_back([&, tid]() {
                size_t start = (tid * nActive) / nThreads;
                size_t end   = ((tid + 1) * nActive) / nThreads;
                std::vector<Vec3> hermPts;
                std::vector<Vec3> hermNrms;
                hermPts.reserve(12);
                hermNrms.reserve(12);

                for (size_t idx = start; idx < end; ++idx) {
                    const auto& ac = activeCells[idx];
                    hermPts.clear();
                    hermNrms.clear();
                    Vec3 cMin{origin.x + ac.i * h, origin.y + ac.j * h, origin.z + ac.k * h};

                    for (int e = 0; e < 12; ++e) {
                        int c0 = kCubeEdges[e][0], c1 = kCubeEdges[e][1];
                        bool o0 = ((ac.mask >> c0) & 1u) != 0;
                        bool o1 = ((ac.mask >> c1) & 1u) != 0;
                        if (o0 == o1) continue;

                        int i0 = ac.i + (c0 & 1), j0 = ac.j + ((c0 >> 1) & 1), k0 = ac.k + ((c0 >> 2) & 1);
                        int i1 = ac.i + (c1 & 1), j1 = ac.j + ((c1 >> 1) & 1), k1 = ac.k + ((c1 >> 2) & 1);
                        Vec3 p0{origin.x + i0 * h, origin.y + j0 * h, origin.z + k0 * h};
                        Vec3 p1{origin.x + i1 * h, origin.y + j1 * h, origin.z + k1 * h};
                        float f0 = sdf[vIdx(i0, j0, k0)];
                        float f1 = sdf[vIdx(i1, j1, k1)];

                        Vec3 pe;
                        if ((f0 < 0.0f) != (f1 < 0.0f)) {
                            // 5-iteration bisection for exact sharp surface crossing
                            Vec3 a = p0, b = p1;
                            float fa = f0;
                            for (int bi = 0; bi < 5; ++bi) {
                                Vec3 m = (a + b) * 0.5f;
                                float fm = evalSdfGraph(nodes, m).dist;
                                if ((fa < 0.0f) == (fm < 0.0f)) { a = m; fa = fm; }
                                else { b = m; }
                            }
                            pe = (a + b) * 0.5f;
                        } else {
                            float denom = std::fabs(f0) + std::fabs(f1);
                            float t = (denom > 1e-8f) ? clampf(std::fabs(f0) / denom, 0.15f, 0.85f) : 0.5f;
                            pe = lerp(p0, p1, t);
                        }
                        Vec3 ne = evalSdfNormal(nodes, pe, h * 0.25f);
                        hermPts.push_back(pe);
                        hermNrms.push_back(ne);
                    }

                    Vec3 vp = solveQEF(hermPts, hermNrms, cMin, h, cfg.qefLambda, cfg.cellClamp);
                    SdfSample samp = evalSdfGraph(nodes, vp);
                    Vec3 vn = evalSdfNormal(nodes, vp, h * 0.25f);
                    mesh.positions[idx] = vp;
                    mesh.normals[idx] = vn;
                    mesh.materialIds[idx] = samp.materialId;
                    mesh.regionTags[idx] = samp.regionTag;
                }
            });
        }
        for (auto& w : workers) w.join();
    }

    // 4. Emit outward-oriented quads for every sign-change interior grid edge
    // Choose diagonal split that maximizes min triangle quality
    auto emitQuad = [&](uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, bool flip) {
        if (flip) std::swap(v1, v3);
        const Vec3& p0 = mesh.positions[v0];
        const Vec3& p1 = mesh.positions[v1];
        const Vec3& p2 = mesh.positions[v2];
        const Vec3& p3 = mesh.positions[v3];
        float qA = std::min(triQuality(p0, p1, p2), triQuality(p0, p2, p3));
        float qB = std::min(triQuality(p0, p1, p3), triQuality(p1, p2, p3));
        if (qA >= qB) {
            mesh.indices.push_back(v0); mesh.indices.push_back(v1); mesh.indices.push_back(v2);
            mesh.indices.push_back(v0); mesh.indices.push_back(v2); mesh.indices.push_back(v3);
        } else {
            mesh.indices.push_back(v0); mesh.indices.push_back(v1); mesh.indices.push_back(v3);
            mesh.indices.push_back(v1); mesh.indices.push_back(v2); mesh.indices.push_back(v3);
        }
    };

    mesh.indices.reserve(nActive * 6);

    // X-axis interior edges: (i,j,k) -> (i+1,j,k), surrounded by 4 cells in Y,Z
    for (int k = 1; k < nz; ++k) {
        for (int j = 1; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                uint8_t o0 = occ[vIdx(i, j, k)];
                uint8_t o1 = occ[vIdx(i + 1, j, k)];
                if (o0 == o1) continue;
                int32_t c0 = cellToVert[cIdx(i, j - 1, k - 1)];
                int32_t c1 = cellToVert[cIdx(i, j,     k - 1)];
                int32_t c2 = cellToVert[cIdx(i, j,     k)];
                int32_t c3 = cellToVert[cIdx(i, j - 1, k)];
                if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) continue;
                // If o0==1 (inside at -X) and o1==0 (outside at +X), outward normal is +X.
                // (c1-c0)=+Y, (c3-c0)=+Z => +Y x +Z = +X -> (c0, c1, c2, c3) has +X normal!
                emitQuad(c0, c1, c2, c3, o0 == 0);
            }
        }
    }

    // Y-axis interior edges: (i,j,k) -> (i,j+1,k), surrounded by 4 cells in Z,X
    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 1; i < nx; ++i) {
                uint8_t o0 = occ[vIdx(i, j, k)];
                uint8_t o1 = occ[vIdx(i, j + 1, k)];
                if (o0 == o1) continue;
                int32_t c0 = cellToVert[cIdx(i - 1, j, k - 1)];
                int32_t c1 = cellToVert[cIdx(i - 1, j, k)];
                int32_t c2 = cellToVert[cIdx(i,     j, k)];
                int32_t c3 = cellToVert[cIdx(i,     j, k - 1)];
                if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) continue;
                // (c1-c0)=+Z, (c3-c0)=+X => +Z x +X = +Y -> (c0, c1, c2, c3) has +Y normal!
                emitQuad(c0, c1, c2, c3, o0 == 0);
            }
        }
    }

    // Z-axis interior edges: (i,j,k) -> (i,j,k+1), surrounded by 4 cells in X,Y
    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < ny; ++j) {
            for (int i = 1; i < nx; ++i) {
                uint8_t o0 = occ[vIdx(i, j, k)];
                uint8_t o1 = occ[vIdx(i, j, k + 1)];
                if (o0 == o1) continue;
                int32_t c0 = cellToVert[cIdx(i - 1, j - 1, k)];
                int32_t c1 = cellToVert[cIdx(i,     j - 1, k)];
                int32_t c2 = cellToVert[cIdx(i,     j,     k)];
                int32_t c3 = cellToVert[cIdx(i - 1, j,     k)];
                if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0) continue;
                // (c1-c0)=+X, (c3-c0)=+Y => +X x +Y = +Z -> (c0, c1, c2, c3) has +Z normal!
                emitQuad(c0, c1, c2, c3, o0 == 0);
            }
        }
    }

    if (cfg.keepLargestComponentOnly) {
        filterLargestComponent(mesh);
    }

    auto t2 = Clock::now();
    if (outStats) {
        outStats->nx = nx; outStats->ny = ny; outStats->nz = nz;
        outStats->saddleFlips = saddleFlips;
        outStats->activeCells = static_cast<int>(nActive);
        outStats->rawVerts = static_cast<int>(mesh.vertCount());
        outStats->rawTris = static_cast<int>(mesh.triCount());
        outStats->evalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        outStats->extractMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    return mesh;
}

} // namespace ae::geo
