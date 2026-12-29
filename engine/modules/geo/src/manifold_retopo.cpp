#include "ae/geo/manifold_retopo.hpp"
#include "meshoptimizer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <queue>
#include <unordered_map>

namespace ae::geo {

namespace {

using Clock = std::chrono::steady_clock;

struct DVec3 {
    double x = 0, y = 0, z = 0;
    DVec3 operator+(const DVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    DVec3 operator-(const DVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    DVec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 toFloat() const { return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)}; }
};
inline DVec3 toDouble(const Vec3& v) { return {v.x, v.y, v.z}; }
inline double ddot(const DVec3& a, const DVec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline DVec3 dcross(const DVec3& a, const DVec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline double dlenSq(const DVec3& a) { return ddot(a, a); }
inline double dlen(const DVec3& a) { return std::sqrt(dlenSq(a)); }
inline DVec3 dnorm(const DVec3& a) {
    double l = dlen(a);
    return (l > 1e-15) ? (a * (1.0 / l)) : DVec3{0, 1, 0};
}

struct Quadric {
    double q[10] = {0};
    void addPlane(double a, double b, double c, double d, double w = 1.0) {
        q[0] += w*a*a; q[1] += w*a*b; q[2] += w*a*c; q[3] += w*a*d;
        q[4] += w*b*b; q[5] += w*b*c; q[6] += w*b*d;
        q[7] += w*c*c; q[8] += w*c*d;
        q[9] += w*d*d;
    }
    Quadric operator+(const Quadric& o) const {
        Quadric r;
        for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
        return r;
    }
    double eval(const DVec3& p) const {
        double x = p.x, y = p.y, z = p.z;
        return q[0]*x*x + 2*q[1]*x*y + 2*q[2]*x*z + 2*q[3]*x
             + q[4]*y*y + 2*q[5]*y*z + 2*q[6]*y
             + q[7]*z*z + 2*q[8]*z + q[9];
    }
    bool solveOptimal(DVec3& out) const {
        double a00 = q[0], a01 = q[1], a02 = q[2];
        double a11 = q[4], a12 = q[5], a22 = q[7];
        double det = a00*(a11*a22 - a12*a12) - a01*(a01*a22 - a12*a02) + a02*(a01*a12 - a11*a02);
        if (std::fabs(det) < 1e-12) return false;
        double inv = 1.0 / det;
        double c00 =  (a11*a22 - a12*a12)*inv;
        double c01 = -(a01*a22 - a12*a02)*inv;
        double c02 =  (a01*a12 - a11*a02)*inv;
        double c11 =  (a00*a22 - a02*a02)*inv;
        double c12 = -(a00*a12 - a01*a02)*inv;
        double c22 =  (a00*a11 - a01*a01)*inv;
        double b0 = -q[3], b1 = -q[6], b2 = -q[8];
        out.x = c00*b0 + c01*b1 + c02*b2;
        out.y = c01*b0 + c11*b1 + c12*b2;
        out.z = c02*b0 + c12*b1 + c22*b2;
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    }
};

struct Tri {
    uint32_t v[3];
    bool alive = true;
};

struct CollapseCand {
    double cost;
    uint32_t u, v;
    uint32_t verU, verV;
    DVec3 targetPos;
    bool operator>(const CollapseCand& o) const {
        if (cost != o.cost) return cost > o.cost;
        if (u != o.u) return u > o.u;
        return v > o.v;
    }
};

inline double triQualityD(const DVec3& a, const DVec3& b, const DVec3& c) {
    DVec3 e0 = b - a, e1 = c - b, e2 = a - c;
    double a2 = dlen(dcross(e0, c - a));
    double denom = dlenSq(e0) + dlenSq(e1) + dlenSq(e2);
    return (denom > 1e-18) ? (1.7320508075688772 * a2 / denom) : 0.0;
}

inline uint64_t edgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

// Fast spatial hash for O(1) local self-intersection guard during QEM collapse
struct TriSpatialHash {
    double cellSize = 0.02;
    std::unordered_map<uint64_t, std::vector<uint32_t>> buckets;

    static uint64_t hashCell(int32_t x, int32_t y, int32_t z) {
        uint64_t ux = static_cast<uint64_t>(x) * 73856093ull;
        uint64_t uy = static_cast<uint64_t>(y) * 19349663ull;
        uint64_t uz = static_cast<uint64_t>(z) * 83492791ull;
        return ux ^ uy ^ uz;
    }

    void cellRange(const DVec3& p0, const DVec3& p1, const DVec3& p2, int32_t lo[3], int32_t hi[3]) const {
        double inv = 1.0 / cellSize;
        lo[0] = static_cast<int32_t>(std::floor(std::min({p0.x, p1.x, p2.x}) * inv));
        lo[1] = static_cast<int32_t>(std::floor(std::min({p0.y, p1.y, p2.y}) * inv));
        lo[2] = static_cast<int32_t>(std::floor(std::min({p0.z, p1.z, p2.z}) * inv));
        hi[0] = static_cast<int32_t>(std::floor(std::max({p0.x, p1.x, p2.x}) * inv));
        hi[1] = static_cast<int32_t>(std::floor(std::max({p0.y, p1.y, p2.y}) * inv));
        hi[2] = static_cast<int32_t>(std::floor(std::max({p0.z, p1.z, p2.z}) * inv));
    }

    void insert(uint32_t ti, const DVec3& p0, const DVec3& p1, const DVec3& p2) {
        int32_t lo[3], hi[3];
        cellRange(p0, p1, p2, lo, hi);
        for (int32_t z = lo[2]; z <= hi[2]; ++z)
            for (int32_t y = lo[1]; y <= hi[1]; ++y)
                for (int32_t x = lo[0]; x <= hi[0]; ++x)
                    buckets[hashCell(x, y, z)].push_back(ti);
    }

    void queryCandidates(const DVec3& p0, const DVec3& p1, const DVec3& p2, std::vector<uint32_t>& out) const {
        out.clear();
        int32_t lo[3], hi[3];
        cellRange(p0, p1, p2, lo, hi);
        for (int32_t z = lo[2]; z <= hi[2]; ++z) {
            for (int32_t y = lo[1]; y <= hi[1]; ++y) {
                for (int32_t x = lo[0]; x <= hi[0]; ++x) {
                    auto it = buckets.find(hashCell(x, y, z));
                    if (it != buckets.end()) {
                        out.insert(out.end(), it->second.begin(), it->second.end());
                    }
                }
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
};

} // namespace

void recomputeSmoothNormals(RawMesh& mesh) {
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    mesh.normals.assign(nV, {0, 0, 0});
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t a = mesh.indices[3*t], b = mesh.indices[3*t+1], c = mesh.indices[3*t+2];
        Vec3 fn = cross(mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[a]);
        mesh.normals[a] += fn;
        mesh.normals[b] += fn;
        mesh.normals[c] += fn;
    }
    for (uint32_t i = 0; i < nV; ++i) {
        mesh.normals[i] = normalize(mesh.normals[i]);
    }
}

StaticTopoAudit auditStaticTopologyWithGrad(
    const RawMesh& mesh,
    const std::function<Vec3(const Vec3&)>& sdfGradFn,
    bool checkSelfIntersect) {

    StaticTopoAudit a{};
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    if (nV == 0 || nF == 0) return a;

    // 1. Precompute octahedral-decoded vertex normals (EXACT match with char_qa StaticAudit)
    std::vector<Vec3> octN(nV);
    for (uint32_t i = 0; i < nV; ++i) {
        Vec3 nrm = (i < mesh.normals.size()) ? mesh.normals[i] : Vec3{0, 1, 0};
        int16_t enc[2];
        octEncode(nrm, enc);
        octN[i] = octDecode(enc);
    }

    struct EdgeRec {
        int count = 0;
        int dirPos = 0; // traversed lo -> hi
        int dirNeg = 0; // traversed hi -> lo
        uint32_t firstTri = 0;
        uint32_t secondTri = 0;
    };
    std::unordered_map<uint64_t, EdgeRec> edgeUse;
    edgeUse.reserve(nF * 2);

    std::vector<double> triSignedVol6(nF, 0.0);
    std::vector<std::vector<uint32_t>> triAdj(nF);
    std::vector<uint8_t> triHasOpenEdge(nF, 0);

    auto addEdge = [&](uint32_t u, uint32_t v, uint32_t t) {
        uint32_t lo = std::min(u, v), hi = std::max(u, v);
        uint64_t k = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
        auto& er = edgeUse[k];
        if (er.count == 0) er.firstTri = t;
        else if (er.count == 1) er.secondTri = t;
        er.count++;
        if (u < v) er.dirPos++;
        else er.dirNeg++;
    };

    a.sdfOutwardChecked = static_cast<bool>(sdfGradFn);

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = mesh.indices[3*t], i1 = mesh.indices[3*t+1], i2 = mesh.indices[3*t+2];
        const Vec3& p0 = mesh.positions[i0];
        const Vec3& p1 = mesh.positions[i1];
        const Vec3& p2 = mesh.positions[i2];

        // Exact double-precision 6 * signed tetrahedron volume: dot(p0, cross(p1, p2))
        DVec3 dp0 = toDouble(p0), dp1 = toDouble(p1), dp2 = toDouble(p2);
        triSignedVol6[t] = ddot(dp0, dcross(dp1, dp2));

        Vec3 cr = cross(p1 - p0, p2 - p0);
        float a2 = length(cr);
        if (a2 < 1e-12f) {
            a.degenerateTris++;
            continue;
        }
        Vec3 faceDir = cr / a2;
        Vec3 avgVN = normalize(octN[i0] + octN[i1] + octN[i2]);
        if (dot(faceDir, avgVN) < -0.25f) {
            a.invertedNormalTris++;
        }

        if (a.sdfOutwardChecked) {
            Vec3 centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
            Vec3 g = normalize(sdfGradFn(centroid));
            if (dot(faceDir, g) > 0.0f) a.sdfOutwardTris++;
            else a.sdfInwardTris++;
        }

        addEdge(i0, i1, t);
        addEdge(i1, i2, t);
        addEdge(i2, i0, t);
    }

    if (a.sdfOutwardChecked) {
        int tot = a.sdfOutwardTris + a.sdfInwardTris;
        a.sdfOutwardAgreementRatio = (tot > 0) ? (static_cast<float>(a.sdfOutwardTris) / static_cast<float>(tot)) : 1.0f;
    }

    // 2. Manifoldness + directed half-edge adjacent orientation consistency + adjacency graph
    for (const auto& [k, er] : edgeUse) {
        (void)k;
        if (er.count > 2) {
            a.nonManifoldEdges++;
        } else if (er.count == 1) {
            a.openEdges++;
            triHasOpenEdge[er.firstTri] = 1;
        } else if (er.count == 2) {
            // In an orientable 2-manifold, an interior edge must be traversed once lo->hi and once hi->lo
            if (!(er.dirPos == 1 && er.dirNeg == 1)) {
                a.adjacentInconsistentEdges++;
            }
            triAdj[er.firstTri].push_back(er.secondTri);
            triAdj[er.secondTri].push_back(er.firstTri);
        }
    }

    // 3. Connected-component flood fill & per-closed-component exact signed volume check
    std::vector<uint8_t> vis(nF, 0);
    std::vector<uint32_t> q;
    q.reserve(nF);
    bool haveClosed = false;
    double totalVol = 0.0;

    for (uint32_t start = 0; start < nF; ++start) {
        if (vis[start]) continue;
        a.connectedComponents++;
        vis[start] = 1;
        q.clear();
        q.push_back(start);
        bool compClosed = true;
        double compVol6 = 0.0;

        for (size_t head = 0; head < q.size(); ++head) {
            uint32_t cur = q[head];
            compVol6 += triSignedVol6[cur];
            if (triHasOpenEdge[cur]) compClosed = false;
            for (uint32_t nb : triAdj[cur]) {
                if (!vis[nb]) {
                    vis[nb] = 1;
                    q.push_back(nb);
                }
            }
        }

        double compVol = compVol6 / 6.0;
        a.componentSignedVolumes.push_back(compVol);
        totalVol += compVol;

        if (compClosed) {
            a.closedComponents++;
            if (!haveClosed || compVol < a.minClosedComponentVolume) {
                a.minClosedComponentVolume = compVol;
                haveClosed = true;
            }
            // Reject inverted (negative volume) or zero-volume collapsed closed shells!
            if (compVol <= 0.0) {
                a.invertedVolumeComponents++;
            }
        }
    }
    a.totalSignedVolume = totalVol;

    // 4. Exact spatial-hash triangle-triangle self-intersection check
    if (checkSelfIntersect && nF > 1) {
        a.selfIntersectChecked = true;
        DVec3 bMin = toDouble(mesh.positions[0]), bMax = bMin;
        for (uint32_t i = 1; i < nV; ++i) {
            DVec3 dp = toDouble(mesh.positions[i]);
            bMin.x = std::min(bMin.x, dp.x); bMin.y = std::min(bMin.y, dp.y); bMin.z = std::min(bMin.z, dp.z);
            bMax.x = std::max(bMax.x, dp.x); bMax.y = std::max(bMax.y, dp.y); bMax.z = std::max(bMax.z, dp.z);
        }
        double diag = std::max(1e-6, dlen(bMax - bMin));
        TriSpatialHash sh;
        sh.cellSize = std::max(diag / 48.0, 1e-4);
        sh.buckets.reserve(nF);
        for (uint32_t t = 0; t < nF; ++t) {
            sh.insert(t, toDouble(mesh.positions[mesh.indices[3*t]]),
                         toDouble(mesh.positions[mesh.indices[3*t+1]]),
                         toDouble(mesh.positions[mesh.indices[3*t+2]]));
        }
        std::vector<uint32_t> cands;
        for (uint32_t ta = 0; ta < nF; ++ta) {
            uint32_t a0 = mesh.indices[3*ta], a1 = mesh.indices[3*ta+1], a2 = mesh.indices[3*ta+2];
            sh.queryCandidates(toDouble(mesh.positions[a0]), toDouble(mesh.positions[a1]), toDouble(mesh.positions[a2]), cands);
            for (uint32_t tb : cands) {
                if (tb <= ta) continue;
                uint32_t b0 = mesh.indices[3*tb], b1 = mesh.indices[3*tb+1], b2 = mesh.indices[3*tb+2];
                if (a0 == b0 || a0 == b1 || a0 == b2 ||
                    a1 == b0 || a1 == b1 || a1 == b2 ||
                    a2 == b0 || a2 == b1 || a2 == b2) continue;
                Vec3 hit{};
                if (triTriIntersect(mesh.positions[a0], mesh.positions[a1], mesh.positions[a2],
                                    mesh.positions[b0], mesh.positions[b1], mesh.positions[b2], hit)) {
                    a.selfIntersectingTriPairs++;
                }
            }
        }
    }

    return a;
}

StaticTopoAudit auditStaticTopology(
    const RawMesh& mesh,
    const std::vector<SdfNode>* sdfNodes,
    bool checkSelfIntersect) {
    if (sdfNodes && !sdfNodes->empty()) {
        return auditStaticTopologyWithGrad(
            mesh,
            [sdfNodes](const Vec3& p) { return evalSdfNormal(*sdfNodes, p, 0.002f); },
            checkSelfIntersect);
    }
    return auditStaticTopologyWithGrad(mesh, {}, checkSelfIntersect);
}

RawMesh manifoldRetopo(
    const RawMesh& inMesh,
    const RetopoConfig& cfg,
    const std::vector<float>* vertImportance,
    RetopoStats* outStats,
    const std::vector<SdfNode>* sdfNodes) {

    auto t0 = Clock::now();
    const uint32_t nV = inMesh.vertCount();
    const uint32_t nF = inMesh.triCount();

    RetopoStats st{};
    st.inVerts = nV;
    st.inTris = nF;

    if (nV == 0 || nF == 0) {
        if (outStats) *outStats = st;
        return inMesh;
    }

    std::vector<DVec3> pos(nV);
    for (uint32_t i = 0; i < nV; ++i) pos[i] = toDouble(inMesh.positions[i]);
    std::vector<uint8_t> matId = inMesh.materialIds;
    std::vector<uint8_t> regTag = inMesh.regionTags;
    if (matId.size() != nV) matId.assign(nV, 0);
    if (regTag.size() != nV) regTag.assign(nV, 0);

    std::vector<double> imp(nV, 1.0);
    if (vertImportance && vertImportance->size() == nV) {
        for (uint32_t i = 0; i < nV; ++i) imp[i] = std::max(0.1, static_cast<double>((*vertImportance)[i]));
    }

    std::vector<Tri> tris(nF);
    std::vector<std::vector<uint32_t>> vTris(nV);
    for (uint32_t t = 0; t < nF; ++t) {
        tris[t].v[0] = inMesh.indices[3*t];
        tris[t].v[1] = inMesh.indices[3*t+1];
        tris[t].v[2] = inMesh.indices[3*t+2];
        tris[t].alive = true;
        vTris[tris[t].v[0]].push_back(t);
        vTris[tris[t].v[1]].push_back(t);
        vTris[tris[t].v[2]].push_back(t);
    }

    DVec3 bMin = pos[0], bMax = pos[0];
    for (const auto& p : pos) {
        bMin.x = std::min(bMin.x, p.x); bMin.y = std::min(bMin.y, p.y); bMin.z = std::min(bMin.z, p.z);
        bMax.x = std::max(bMax.x, p.x); bMax.y = std::max(bMax.y, p.y); bMax.z = std::max(bMax.z, p.z);
    }
    double diag = std::max(1e-6, dlen(bMax - bMin));
    double minArea2 = (diag * 1e-5) * (diag * 1e-5);

    // Initialize spatial hash for local self-intersection guard
    TriSpatialHash sHash;
    sHash.cellSize = std::max(diag / 48.0, 1e-3);
    if (cfg.checkLocalSelfIntersect) {
        sHash.buckets.reserve(nF);
        for (uint32_t t = 0; t < nF; ++t) {
            sHash.insert(t, pos[tris[t].v[0]], pos[tris[t].v[1]], pos[tris[t].v[2]]);
        }
    }

    // Initialize area-weighted plane quadrics (preserves sharp geometric creases!)
    std::vector<Quadric> vQ(nV);
    for (uint32_t t = 0; t < nF; ++t) {
        const auto& tr = tris[t];
        DVec3 p0 = pos[tr.v[0]], p1 = pos[tr.v[1]], p2 = pos[tr.v[2]];
        DVec3 cr = dcross(p1 - p0, p2 - p0);
        double a2 = dlen(cr);
        if (a2 < 1e-16) continue;
        DVec3 n = cr * (1.0 / a2);
        double d = -ddot(n, p0);
        double w = 0.5 * a2;
        for (int k = 0; k < 3; ++k) {
            vQ[tr.v[k]].addPlane(n.x, n.y, n.z, d, w * imp[tr.v[k]]);
        }
    }

    std::vector<bool> vAlive(nV, true);
    std::vector<uint32_t> vVer(nV, 0);

    auto collectNeighbors = [&](uint32_t u, std::vector<uint32_t>& out) {
        out.clear();
        for (uint32_t ti : vTris[u]) {
            if (!tris[ti].alive) continue;
            for (int k = 0; k < 3; ++k) {
                uint32_t nb = tris[ti].v[k];
                if (nb != u) out.push_back(nb);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    };

    auto evalEdge = [&](uint32_t u, uint32_t v, CollapseCand& out) -> bool {
        if (u == v || !vAlive[u] || !vAlive[v]) return false;
        if (u > v) std::swap(u, v);
        Quadric Q = vQ[u] + vQ[v];
        DVec3 mid = (pos[u] + pos[v]) * 0.5;
        DVec3 opt = mid;
        double bestCost = Q.eval(mid);
        DVec3 cands[2] = {pos[u], pos[v]};
        for (int i = 0; i < 2; ++i) {
            double c = Q.eval(cands[i]);
            if (c < bestCost) { bestCost = c; opt = cands[i]; }
        }
        DVec3 solved;
        double eLen = dlen(pos[u] - pos[v]);
        if (Q.solveOptimal(solved)) {
            if (dlen(solved - mid) <= std::max(eLen * 1.15, diag * 1e-4)) {
                double c = Q.eval(solved);
                if (c < bestCost) { bestCost = c; opt = solved; }
            }
        }
        double edgeImp = 0.5 * (imp[u] + imp[v]);
        // Slight penalty for crossing material boundaries to preserve crisp shader seams
        double matPen = (matId[u] != matId[v]) ? 1e-6 * diag * diag : 0.0;
        double finalCost = std::max(0.0, bestCost) * edgeImp + 1.5e-7 * (eLen * eLen) * edgeImp + matPen;
        out = {finalCost, u, v, vVer[u], vVer[v], opt};
        return true;
    };

    std::priority_queue<CollapseCand, std::vector<CollapseCand>, std::greater<CollapseCand>> pq;
    {
        std::unordered_map<uint64_t, bool> seen;
        seen.reserve(nF * 2);
        for (uint32_t t = 0; t < nF; ++t) {
            uint32_t es[3][2] = {
                {tris[t].v[0], tris[t].v[1]},
                {tris[t].v[1], tris[t].v[2]},
                {tris[t].v[2], tris[t].v[0]}
            };
            for (auto& e : es) {
                uint64_t k = edgeKey(e[0], e[1]);
                if (seen.emplace(k, true).second) {
                    CollapseCand cc;
                    if (evalEdge(e[0], e[1], cc)) pq.push(cc);
                }
            }
        }
    }

    uint32_t aliveTris = nF;
    std::vector<uint32_t> nu, nv, common, touched, hashCands;
    std::vector<DVec3> newFaceN;
    std::vector<std::array<uint32_t, 3>> newFaceVerts;

    while (aliveTris > cfg.targetTris && !pq.empty()) {
        CollapseCand c = pq.top();
        pq.pop();
        uint32_t u = c.u, v = c.v;
        if (!vAlive[u] || !vAlive[v]) continue;
        if (vVer[u] != c.verU || vVer[v] != c.verV) continue;

        // 1. Strict 2-manifold Link Condition: |N(u) ∩ N(v)| == 2
        collectNeighbors(u, nu);
        collectNeighbors(v, nv);
        common.clear();
        std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(), std::back_inserter(common));
        if (common.size() != 2) continue;

        // Collect all alive triangles incident to u or v
        touched.clear();
        for (uint32_t ti : vTris[u]) if (tris[ti].alive) touched.push_back(ti);
        for (uint32_t ti : vTris[v]) if (tris[ti].alive) touched.push_back(ti);
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

        // Ensure exactly 2 triangles share edge (u, v)
        int sharedTris = 0;
        for (uint32_t ti : touched) {
            const auto& tr = tris[ti];
            bool hasU = (tr.v[0] == u || tr.v[1] == u || tr.v[2] == u);
            bool hasV = (tr.v[0] == v || tr.v[1] == v || tr.v[2] == v);
            if (hasU && hasV) sharedTris++;
        }
        if (sharedTris != 2) continue;

        // 2. Normal flip + quality + dihedral fold + invN=0 guard
        bool ok = true;
        newFaceN.clear();
        newFaceVerts.clear();
        DVec3 sumAreaN_u{0, 0, 0};

        for (uint32_t ti : touched) {
            const auto& tr = tris[ti];
            bool hasU = (tr.v[0] == u || tr.v[1] == u || tr.v[2] == u);
            bool hasV = (tr.v[0] == v || tr.v[1] == v || tr.v[2] == v);
            if (hasU && hasV) continue; // removed by collapse

            uint32_t nv0 = (tr.v[0] == v) ? u : tr.v[0];
            uint32_t nv1 = (tr.v[1] == v) ? u : tr.v[1];
            uint32_t nv2 = (tr.v[2] == v) ? u : tr.v[2];
            if (nv0 == nv1 || nv1 == nv2 || nv2 == nv0) { ok = false; break; }

            DVec3 o0 = pos[tr.v[0]], o1 = pos[tr.v[1]], o2 = pos[tr.v[2]];
            DVec3 p0 = (nv0 == u) ? c.targetPos : pos[nv0];
            DVec3 p1 = (nv1 == u) ? c.targetPos : pos[nv1];
            DVec3 p2 = (nv2 == u) ? c.targetPos : pos[nv2];

            DVec3 ocr = dcross(o1 - o0, o2 - o0);
            DVec3 ncr = dcross(p1 - p0, p2 - p0);
            double oa = dlen(ocr), na = dlen(ncr);
            if (na < minArea2) { ok = false; break; }
            if (oa > 1e-16 && ddot(ocr, ncr) / (oa * na) < cfg.minNormalDot) {
                st.rejectedFold++;
                ok = false;
                break;
            }
            if (triQualityD(p0, p1, p2) < cfg.minTriQuality) { ok = false; break; }

            sumAreaN_u = sumAreaN_u + ncr;
            newFaceN.push_back(ncr * (1.0 / na));
            newFaceVerts.push_back({nv0, nv1, nv2});
        }
        if (!ok) continue;

        // 2b. Dihedral-fold guard between pairs of post-collapse 1-ring faces sharing an edge at u
        DVec3 unitU = dnorm(sumAreaN_u);
        for (size_t a = 0; a < newFaceN.size() && ok; ++a) {
            if (ddot(newFaceN[a], unitU) < cfg.minInvNDot) {
                st.rejectedInvN++;
                ok = false;
                break;
            }
            for (size_t b = a + 1; b < newFaceN.size(); ++b) {
                int shared = 0;
                for (int ka = 0; ka < 3; ++ka)
                    for (int kb = 0; kb < 3; ++kb)
                        if (newFaceVerts[a][ka] == newFaceVerts[b][kb]) shared++;
                if (shared == 2 && ddot(newFaceN[a], newFaceN[b]) < cfg.minDihedralDot) {
                    st.rejectedFold++;
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) continue;

        // 3. Spatial-hash local self-intersection guard
        if (cfg.checkLocalSelfIntersect) {
            for (size_t fi = 0; fi < newFaceVerts.size() && ok; ++fi) {
                const auto& fv = newFaceVerts[fi];
                DVec3 p0 = (fv[0] == u) ? c.targetPos : pos[fv[0]];
                DVec3 p1 = (fv[1] == u) ? c.targetPos : pos[fv[1]];
                DVec3 p2 = (fv[2] == u) ? c.targetPos : pos[fv[2]];
                Vec3 fp0 = p0.toFloat(), fp1 = p1.toFloat(), fp2 = p2.toFloat();

                sHash.queryCandidates(p0, p1, p2, hashCands);
                for (uint32_t oti : hashCands) {
                    if (!tris[oti].alive) continue;
                    const auto& otr = tris[oti];
                    // Skip any triangle that shares u, v, or any vertex of fv
                    bool shares = false;
                    for (int k = 0; k < 3; ++k) {
                        uint32_t ov = otr.v[k];
                        if (ov == u || ov == v || ov == fv[0] || ov == fv[1] || ov == fv[2]) {
                            shares = true; break;
                        }
                    }
                    if (shares) continue;
                    Vec3 hit{};
                    if (triTriIntersect(fp0, fp1, fp2,
                                        pos[otr.v[0]].toFloat(), pos[otr.v[1]].toFloat(), pos[otr.v[2]].toFloat(),
                                        hit)) {
                        st.rejectedSelfHit++;
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) continue;
        }

        // Execute collapse: merge v into u at targetPos
        pos[u] = c.targetPos;
        vQ[u] = vQ[u] + vQ[v];
        imp[u] = std::max(imp[u], imp[v]);
        vAlive[v] = false;
        vVer[u]++;
        vVer[v]++;

        for (uint32_t ti : touched) {
            auto& tr = tris[ti];
            if (!tr.alive) continue;
            bool hasU = (tr.v[0] == u || tr.v[1] == u || tr.v[2] == u);
            bool hasV = (tr.v[0] == v || tr.v[1] == v || tr.v[2] == v);
            if (hasU && hasV) {
                tr.alive = false;
                aliveTris--;
            } else if (hasV) {
                for (int k = 0; k < 3; ++k) if (tr.v[k] == v) tr.v[k] = u;
                vTris[u].push_back(ti);
                if (cfg.checkLocalSelfIntersect) {
                    sHash.insert(ti, pos[tr.v[0]], pos[tr.v[1]], pos[tr.v[2]]);
                }
            } else if (hasU && cfg.checkLocalSelfIntersect) {
                sHash.insert(ti, pos[tr.v[0]], pos[tr.v[1]], pos[tr.v[2]]);
            }
        }
        vTris[v].clear();
        vTris[u].erase(
            std::remove_if(vTris[u].begin(), vTris[u].end(), [&](uint32_t ti) { return !tris[ti].alive; }),
            vTris[u].end());
        std::sort(vTris[u].begin(), vTris[u].end());
        vTris[u].erase(std::unique(vTris[u].begin(), vTris[u].end()), vTris[u].end());

        collectNeighbors(u, nu);
        for (uint32_t nb : nu) {
            CollapseCand nc;
            if (evalEdge(u, nb, nc)) pq.push(nc);
        }
    }

    // Compact live vertices & triangles
    std::vector<int32_t> remap(nV, -1);
    RawMesh out;
    out.positions.reserve(nV);
    out.materialIds.reserve(nV);
    out.regionTags.reserve(nV);
    out.indices.reserve(aliveTris * 3);

    for (uint32_t t = 0; t < nF; ++t) {
        if (!tris[t].alive) continue;
        for (int k = 0; k < 3; ++k) {
            uint32_t vi = tris[t].v[k];
            if (remap[vi] < 0) {
                remap[vi] = static_cast<int32_t>(out.positions.size());
                out.positions.push_back(pos[vi].toFloat());
                out.materialIds.push_back(matId[vi]);
                out.regionTags.push_back(regTag[vi]);
            }
            out.indices.push_back(static_cast<uint32_t>(remap[vi]));
        }
    }

    uint32_t outV = out.vertCount();
    uint32_t outF = out.triCount();

    // Optional gentle volume-preserving Taubin smoothing (feature-aware: skips sharp creases!)
    if (cfg.taubinIters > 0 && outV > 0) {
        std::vector<std::vector<uint32_t>> adj(outV);
        std::vector<std::vector<uint32_t>> v2f(outV);
        for (uint32_t t = 0; t < outF; ++t) {
            uint32_t a = out.indices[3*t], b = out.indices[3*t+1], c = out.indices[3*t+2];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
            v2f[a].push_back(t); v2f[b].push_back(t); v2f[c].push_back(t);
        }
        for (auto& nb : adj) {
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
        }

        // Mark sharp crease vertices (any pair of incident faces with dot < 0.60) so bevels stay razor-sharp!
        std::vector<bool> isSharp(outV, false);
        std::vector<Vec3> fNorm(outF);
        for (uint32_t t = 0; t < outF; ++t) {
            uint32_t a = out.indices[3*t], b = out.indices[3*t+1], c = out.indices[3*t+2];
            fNorm[t] = normalize(cross(out.positions[b] - out.positions[a], out.positions[c] - out.positions[a]));
        }
        for (uint32_t i = 0; i < outV; ++i) {
            for (size_t a = 0; a < v2f[i].size() && !isSharp[i]; ++a) {
                for (size_t b = a + 1; b < v2f[i].size(); ++b) {
                    if (dot(fNorm[v2f[i][a]], fNorm[v2f[i][b]]) < 0.62f) {
                        isSharp[i] = true;
                        break;
                    }
                }
            }
        }

        auto taubinPass = [&](float factor) {
            std::vector<Vec3> nextPos = out.positions;
            for (uint32_t i = 0; i < outV; ++i) {
                if (adj[i].empty() || isSharp[i]) continue;
                Vec3 avg{0, 0, 0};
                for (uint32_t j : adj[i]) avg += out.positions[j];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                Vec3 cand = out.positions[i] + (avg - out.positions[i]) * factor;
                bool ok = true;
                for (uint32_t t : v2f[i]) {
                    uint32_t a = out.indices[3*t], b = out.indices[3*t+1], c = out.indices[3*t+2];
                    Vec3 o0 = out.positions[a], o1 = out.positions[b], o2 = out.positions[c];
                    Vec3 n0 = (a == i) ? cand : o0;
                    Vec3 n1 = (b == i) ? cand : o1;
                    Vec3 n2 = (c == i) ? cand : o2;
                    Vec3 oc = cross(o1 - o0, o2 - o0);
                    Vec3 nc = cross(n1 - n0, n2 - n0);
                    float oa = length(oc), na = length(nc);
                    if (na < static_cast<float>(minArea2) || (oa > 1e-10f && dot(oc, nc) / (oa * na) < 0.55f)) {
                        ok = false; break;
                    }
                }
                if (ok) nextPos[i] = cand;
            }
            out.positions.swap(nextPos);
        };
        for (int it = 0; it < cfg.taubinIters; ++it) {
            taubinPass(0.24f);
            taubinPass(-0.25f);
        }
    }

    // Recompute smooth vertex normals & run targeted invN=0 guarantee pass
    recomputeSmoothNormals(out);
    for (int fixIter = 0; fixIter < 12; ++fixIter) {
        StaticTopoAudit aud = auditStaticTopology(out, nullptr, false);
        if (aud.invertedNormalTris == 0) break;

        // Build adjacency only if needed
        std::vector<std::vector<uint32_t>> adj(outV);
        for (uint32_t t = 0; t < outF; ++t) {
            uint32_t a = out.indices[3*t], b = out.indices[3*t+1], c = out.indices[3*t+2];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
        std::vector<bool> badVert(outV, false);
        for (uint32_t t = 0; t < outF; ++t) {
            uint32_t a = out.indices[3*t], b = out.indices[3*t+1], c = out.indices[3*t+2];
            Vec3 cr = cross(out.positions[b] - out.positions[a], out.positions[c] - out.positions[a]);
            float a2 = length(cr);
            if (a2 < 1e-9f) continue;
            Vec3 fdir = cr / a2;
            Vec3 avgVN = normalize(out.normals[a] + out.normals[b] + out.normals[c]);
            if (dot(fdir, avgVN) < 0.05f) {
                badVert[a] = badVert[b] = badVert[c] = true;
            }
        }
        std::vector<Vec3> nextPos = out.positions;
        for (uint32_t i = 0; i < outV; ++i) {
            if (!badVert[i] || adj[i].empty()) continue;
            Vec3 avg{0, 0, 0};
            for (uint32_t j : adj[i]) avg += out.positions[j];
            avg = avg * (1.0f / static_cast<float>(adj[i].size()));
            nextPos[i] = lerp(out.positions[i], avg, 0.35f);
        }
        out.positions.swap(nextPos);
        recomputeSmoothNormals(out);
    }

    // 4. meshoptimizer vertex-cache / overdraw / vertex-fetch optimization + meshlet measurement (64v/124t)
    uint32_t meshletCnt = 0;
    if (cfg.optimizeMeshopt && outV > 0 && outF > 0) {
        meshopt_optimizeVertexCache(out.indices.data(), out.indices.data(), out.indices.size(), outV);
        meshopt_optimizeOverdraw(out.indices.data(), out.indices.data(), out.indices.size(),
                                 &out.positions[0].x, outV, sizeof(Vec3), 1.05f);
        std::vector<uint32_t> remapV(outV);
        size_t uniqueV = meshopt_optimizeVertexFetchRemap(remapV.data(), out.indices.data(), out.indices.size(), outV);
        meshopt_remapIndexBuffer(out.indices.data(), out.indices.data(), out.indices.size(), remapV.data());
        std::vector<Vec3> newPos(uniqueV), newNrm(uniqueV);
        std::vector<uint8_t> newMat(uniqueV), newReg(uniqueV);
        meshopt_remapVertexBuffer(newPos.data(), out.positions.data(), outV, sizeof(Vec3), remapV.data());
        meshopt_remapVertexBuffer(newNrm.data(), out.normals.data(), outV, sizeof(Vec3), remapV.data());
        meshopt_remapVertexBuffer(newMat.data(), out.materialIds.data(), outV, sizeof(uint8_t), remapV.data());
        meshopt_remapVertexBuffer(newReg.data(), out.regionTags.data(), outV, sizeof(uint8_t), remapV.data());
        out.positions.swap(newPos);
        out.normals.swap(newNrm);
        out.materialIds.swap(newMat);
        out.regionTags.swap(newReg);
        outV = out.vertCount();

        size_t maxMeshlets = meshopt_buildMeshletsBound(out.indices.size(), 64, 124);
        std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
        std::vector<uint32_t> mVerts(maxMeshlets * 64);
        std::vector<uint8_t> mTris(maxMeshlets * 124 * 3);
        meshletCnt = static_cast<uint32_t>(meshopt_buildMeshlets(
            meshlets.data(), mVerts.data(), mTris.data(),
            out.indices.data(), out.indices.size(),
            &out.positions[0].x, outV, sizeof(Vec3), 64, 124, 0.5f));
        meshlets.resize(meshletCnt);
        if (outStats && meshletCnt > 0) {
            const auto& last = meshlets.back();
            mVerts.resize(last.vertex_offset + last.vertex_count);
            mTris.resize(last.triangle_offset + ((last.triangle_count * 3u + 3u) & ~3u));
            st.meshlets.resize(meshletCnt);
            for (uint32_t mi = 0; mi < meshletCnt; ++mi) {
                const auto& m = meshlets[mi];
                meshopt_Bounds bnd = meshopt_computeMeshletBounds(
                    &mVerts[m.vertex_offset], &mTris[m.triangle_offset],
                    m.triangle_count, &out.positions[0].x, outV, sizeof(Vec3));
                st.meshlets[mi] = {
                    m.vertex_offset, m.triangle_offset, m.vertex_count, m.triangle_count,
                    {bnd.center[0], bnd.center[1], bnd.center[2]}, bnd.radius,
                    {bnd.cone_apex[0], bnd.cone_apex[1], bnd.cone_apex[2]},
                    {bnd.cone_axis[0], bnd.cone_axis[1], bnd.cone_axis[2]},
                    bnd.cone_cutoff
                };
            }
            st.meshletVertices = std::move(mVerts);
            st.meshletTriangles = std::move(mTris);
        }
    }

    StaticTopoAudit finalAudit = auditStaticTopology(out, sdfNodes, cfg.checkLocalSelfIntersect);
    auto t1 = Clock::now();
    if (outStats) {
        st.outVerts = out.vertCount();
        st.outTris = out.triCount();
        st.nonManifoldEdges = finalAudit.nonManifoldEdges;
        st.openEdges = finalAudit.openEdges;
        st.degenerateTris = finalAudit.degenerateTris;
        st.invertedNormalTris = finalAudit.invertedNormalTris;
        st.adjacentInconsistentEdges = finalAudit.adjacentInconsistentEdges;
        st.invertedVolumeComponents = finalAudit.invertedVolumeComponents;
        st.totalSignedVolume = finalAudit.totalSignedVolume;
        st.sdfOutwardAgreementRatio = finalAudit.sdfOutwardAgreementRatio;
        st.selfIntersectingTriPairs = finalAudit.selfIntersectingTriPairs;
        st.topoPassed = finalAudit.passed();
        st.finalAudit = finalAudit;
        st.meshletCount = meshletCnt;
        st.cpuMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        *outStats = st;
    }
    return out;
}

} // namespace ae::geo
