#include "ae/geo/uv_pbr.hpp"
#include "ae/geo/surf_program.hpp"
#include "xatlas.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

namespace ae::geo {

namespace {

using Clock = std::chrono::steady_clock;

inline uint8_t toByte(float x) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(clamp01(x) * 255.0f)), 0, 255));
}

inline float linearToSrgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * detPow(c, 1.0f / 2.4f) - 0.055f);
}

// Compute discrete mean curvature per welded vertex (positive = convex sharp edge/ridge)
std::vector<float> computeVertexCurvature(const RawMesh& mesh) {
    const uint32_t nV = mesh.vertCount();
    const uint32_t nF = mesh.triCount();
    std::vector<Vec3> lap(nV, {0, 0, 0});
    std::vector<float> deg(nV, 0.0f);
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = mesh.indices[3*t], i1 = mesh.indices[3*t+1], i2 = mesh.indices[3*t+2];
        lap[i0] += mesh.positions[i1] + mesh.positions[i2]; deg[i0] += 2.0f;
        lap[i1] += mesh.positions[i0] + mesh.positions[i2]; deg[i1] += 2.0f;
        lap[i2] += mesh.positions[i0] + mesh.positions[i1]; deg[i2] += 2.0f;
    }
    // Average edge length for scale-invariant curvature
    double edgeSum = 0.0;
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = mesh.indices[3*t], i1 = mesh.indices[3*t+1];
        edgeSum += length(mesh.positions[i1] - mesh.positions[i0]);
    }
    float avgE = std::max(static_cast<float>(edgeSum / std::max<uint32_t>(nF, 1u)), 1e-4f);

    std::vector<float> curv(nV, 0.0f);
    for (uint32_t i = 0; i < nV; ++i) {
        if (deg[i] > 0.0f) {
            Vec3 avg = lap[i] * (1.0f / deg[i]);
            Vec3 diff = mesh.positions[i] - avg;
            // Positive when vertex protrudes outward along normal (sharp bevel / ridge!)
            float signedC = dot(diff, mesh.normals[i]) / avgE;
            curv[i] = clampf(signedC * 2.2f, -1.0f, 1.0f);
        }
    }
    return curv;
}

// Deterministic 6-ray hemisphere SDF Ambient Occlusion (pure math, 0 ray-mesh cost!)
float computeSdfAO(const std::vector<SdfNode>& nodes, const Vec3& p, const Vec3& n, float scale) {
    if (nodes.empty()) return 1.0f;
    // Build orthonormal basis around n
    Vec3 up = (std::fabs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
    Vec3 t = normalize(cross(up, n));
    Vec3 b = cross(n, t);

    // 5 deterministic golden-angle hemisphere directions + normal
    static constexpr float kDirs[6][3] = {
        { 0.000f,  0.000f, 1.000f},
        { 0.650f,  0.000f, 0.760f},
        {-0.201f,  0.618f, 0.760f},
        {-0.526f, -0.382f, 0.760f},
        {-0.526f,  0.382f, 0.760f},
        { 0.201f, -0.618f, 0.760f}
    };
    float occ = 0.0f;
    for (int i = 0; i < 6; ++i) {
        Vec3 d = normalize(t * kDirs[i][0] + b * kDirs[i][1] + n * kDirs[i][2]);
        float s1 = scale * 0.035f;
        float s2 = scale * 0.095f;
        float d1 = evalSdfGraph(nodes, p + d * s1).dist;
        float d2 = evalSdfGraph(nodes, p + d * s2).dist;
        occ += std::max(0.0f, (s1 - d1) / s1) * 0.65f + std::max(0.0f, (s2 - d2) / s2) * 0.35f;
    }
    return clampf(1.0f - (occ / 6.0f) * 0.85f, 0.0f, 1.0f);
}

// 3-scale inward SDF thickness probe along -n (returns [0, 1])
float computeSdfThickness(const std::vector<SdfNode>& nodes, const Vec3& p, const Vec3& n, float scale) {
    if (nodes.empty()) return 0.5f;
    static constexpr float kScales[3]  = {0.015f, 0.065f, 0.195f};
    static constexpr float kWeights[3] = {0.38f,  0.36f,  0.26f};
    float thick = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float s = std::max(scale * kScales[k], 1e-4f);
        float din = evalSdfGraph(nodes, p - n * s).dist;
        float insideFrac = clamp01(0.5f - din / (2.0f * s));
        thick += insideFrac * kWeights[k];
    }
    return clamp01(thick);
}

struct MatPbrOut {
    Vec3 albedoLinear{0.5f, 0.5f, 0.5f};
    Vec3 normalTS{0.0f, 0.0f, 1.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    Vec3 emissiveLinear{0.0f, 0.0f, 0.0f};
};

// Pure mathematical 3D object-space procedural PBR synthesis powered by ae::surf::SurfProgram256
// with exact tangent-frame (T, B, N) normal projection (0% ML, 0 UV seams, 0 world-axis bump bias!)
MatPbrOut evalProceduralMaterial(
    const std::array<ae::surf::SurfProgram256, 10>& presetTable,
    uint8_t matId,
    const Vec3& p,
    const Vec3& n,
    const Vec4& tangent,
    float curvature,
    float sdfAo,
    float thickness) {
    if (matId >= presetTable.size()) {
        // Explicit neutral fallback for out-of-range material IDs (never silently alias to preset 9)
        return MatPbrOut{};
    }
    ae::surf::SurfEvalInput in{};
    in.localPos     = p;
    in.localNormal  = n;
    in.localTangent = tangent;
    in.worldPos     = p;
    in.worldNormal  = n;
    in.curvature    = curvature;
    in.creviceAo    = sdfAo;
    in.thickness    = thickness;
    const ae::surf::SurfEvalOutput ev = ae::surf::evalSurfProgram(presetTable[matId], in, true);

    MatPbrOut m{};
    m.albedoLinear   = ev.albedoLinear;
    m.normalTS       = ev.normalTS;
    m.roughness      = ev.roughness;
    m.metallic       = ev.metallic;
    m.emissiveLinear = ev.emissiveLinear;
    return m;
}

} // namespace

UvMesh buildXatlasUvMesh(const RawMesh& weldedMesh, int targetAtlasSize, int* outCharts, double* outMs) {
    auto t0 = Clock::now();
    std::vector<float> weldedCurv = computeVertexCurvature(weldedMesh);

    xatlas::Atlas* atlas = xatlas::Create();
    xatlas::MeshDecl decl;
    decl.vertexCount = weldedMesh.vertCount();
    decl.vertexPositionData = weldedMesh.positions.data();
    decl.vertexPositionStride = sizeof(Vec3);
    decl.vertexNormalData = weldedMesh.normals.data();
    decl.vertexNormalStride = sizeof(Vec3);
    decl.indexCount = static_cast<uint32_t>(weldedMesh.indices.size());
    decl.indexData = weldedMesh.indices.data();
    decl.indexFormat = xatlas::IndexFormat::UInt32;
    xatlas::AddMesh(atlas, decl);

    xatlas::ChartOptions chartOpt;
    chartOpt.maxIterations = 1;
    xatlas::PackOptions packOpt;
    packOpt.resolution = static_cast<uint32_t>(targetAtlasSize);
    packOpt.padding = 4;
    packOpt.bilinear = true;
    packOpt.blockAlign = false;
    packOpt.bruteForce = false;
    xatlas::Generate(atlas, chartOpt, packOpt);

    UvMesh out;
    if (atlas->meshCount > 0) {
        const xatlas::Mesh& xm = atlas->meshes[0];
        float invW = 1.0f / std::max<float>(static_cast<float>(atlas->width), 1.0f);
        float invH = 1.0f / std::max<float>(static_cast<float>(atlas->height), 1.0f);

        out.positions.resize(xm.vertexCount);
        out.normals.resize(xm.vertexCount);
        out.uvs.resize(xm.vertexCount);
        out.posIds.resize(xm.vertexCount);
        out.materialIds.resize(xm.vertexCount);
        out.regionTags.resize(xm.vertexCount);
        out.curvature.resize(xm.vertexCount);

        for (uint32_t i = 0; i < xm.vertexCount; ++i) {
            const xatlas::Vertex& xv = xm.vertexArray[i];
            uint32_t orig = xv.xref;
            out.positions[i] = weldedMesh.positions[orig];
            out.normals[i] = weldedMesh.normals[orig];
            out.uvs[i] = {xv.uv[0] * invW, xv.uv[1] * invH};
            out.posIds[i] = orig;
            out.materialIds[i] = (orig < weldedMesh.materialIds.size()) ? weldedMesh.materialIds[orig] : 0u;
            out.regionTags[i] = (orig < weldedMesh.regionTags.size()) ? weldedMesh.regionTags[orig] : 0u;
            out.curvature[i] = weldedCurv[orig];
        }
        out.indices.assign(xm.indexArray, xm.indexArray + xm.indexCount);
        out.chartCount = static_cast<int>(xm.chartCount);
        if (outCharts) *outCharts = out.chartCount;
    }
    xatlas::Destroy(atlas);

    // Compute per-vertex tangents with handedness sign (W1E s6.2 tangent.w preserved!)
    const uint32_t nV = out.vertCount();
    const uint32_t nF = out.triCount();
    std::vector<Vec3> tan1(nV, {0, 0, 0}), tan2(nV, {0, 0, 0});
    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = out.indices[3*t], i1 = out.indices[3*t+1], i2 = out.indices[3*t+2];
        Vec3 e1 = out.positions[i1] - out.positions[i0];
        Vec3 e2 = out.positions[i2] - out.positions[i0];
        float du1 = out.uvs[i1].x - out.uvs[i0].x, dv1 = out.uvs[i1].y - out.uvs[i0].y;
        float du2 = out.uvs[i2].x - out.uvs[i0].x, dv2 = out.uvs[i2].y - out.uvs[i0].y;
        float det = du1 * dv2 - du2 * dv1;
        if (std::fabs(det) < 1e-10f) continue;
        float invDet = 1.0f / det;
        Vec3 T = (e1 * dv2 - e2 * dv1) * invDet;
        Vec3 B = (e2 * du1 - e1 * du2) * invDet;
        tan1[i0] += T; tan1[i1] += T; tan1[i2] += T;
        tan2[i0] += B; tan2[i1] += B; tan2[i2] += B;
    }
    out.tangents.resize(nV);
    for (uint32_t i = 0; i < nV; ++i) {
        const Vec3& n = out.normals[i];
        Vec3 t = tan1[i] - n * dot(n, tan1[i]);
        if (lengthSq(t) < 1e-10f) {
            Vec3 up = (std::fabs(n.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
            t = normalize(cross(up, n));
        } else {
            t = normalize(t);
        }
        float w = (dot(cross(n, t), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
        out.tangents[i] = {t.x, t.y, t.z, w};
    }

    auto t1 = Clock::now();
    if (outMs) *outMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

PbrTextureSet bakeProceduralPbr2K(
    const UvMesh& uvMesh,
    const std::vector<SdfNode>& sdfNodes,
    int resolution,
    uint32_t seed,
    int numThreads) {

    auto t0 = Clock::now();
    PbrTextureSet tex;
    tex.chartCount = uvMesh.chartCount;
    if (resolution <= 0 || resolution > 16384 || uvMesh.vertCount() == 0u || uvMesh.triCount() == 0u) {
        tex.width = 0;
        tex.height = 0;
        return tex;
    }
    const uint32_t nV = uvMesh.vertCount();
    if (uvMesh.normals.size() < nV || uvMesh.tangents.size() < nV ||
        uvMesh.uvs.size() < nV || uvMesh.materialIds.size() < nV || uvMesh.curvature.size() < nV) {
        tex.width = 0;
        tex.height = 0;
        return tex;
    }

    tex.width = resolution;
    tex.height = resolution;
    const size_t nPix = static_cast<size_t>(resolution) * static_cast<size_t>(resolution);
    tex.albedo.assign(nPix * 3, 128);
    tex.normal.assign(nPix * 3, 128);
    for (size_t i = 0; i < nPix; ++i) { tex.normal[3*i] = 128; tex.normal[3*i+1] = 128; tex.normal[3*i+2] = 255; }
    tex.orm.assign(nPix * 3, 128);
    for (size_t i = 0; i < nPix; ++i) { tex.orm[3*i] = 255; tex.orm[3*i+1] = 140; tex.orm[3*i+2] = 0; }
    tex.emissive.assign(nPix * 3, 0);

    // 1. Rasterize UV triangles into deterministic G-buffer (stores tri index + barycentrics)
    std::vector<int32_t> triBuf(nPix, -1);
    std::vector<float> b0Buf(nPix, 0.0f), b1Buf(nPix, 0.0f);

    const uint32_t nF = uvMesh.triCount();
    const float W = static_cast<float>(resolution);
    const float H = static_cast<float>(resolution);

    for (uint32_t t = 0; t < nF; ++t) {
        uint32_t i0 = uvMesh.indices[3*t], i1 = uvMesh.indices[3*t+1], i2 = uvMesh.indices[3*t+2];
        if (i0 >= nV || i1 >= nV || i2 >= nV) continue;
        float x0 = uvMesh.uvs[i0].x * W, y0 = uvMesh.uvs[i0].y * H;
        float x1 = uvMesh.uvs[i1].x * W, y1 = uvMesh.uvs[i1].y * H;
        float x2 = uvMesh.uvs[i2].x * W, y2 = uvMesh.uvs[i2].y * H;

        int minX = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        int maxX = std::min(resolution - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        int minY = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        int maxY = std::min(resolution - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

        float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::fabs(area) < 1e-6f) continue;
        float invA = 1.0f / area;

        for (int py = minY; py <= maxY; ++py) {
            float cy = static_cast<float>(py) + 0.5f;
            for (int px = minX; px <= maxX; ++px) {
                float cx = static_cast<float>(px) + 0.5f;
                float w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * invA;
                float w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * invA;
                float w2 = 1.0f - w0 - w1;
                if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                    size_t idx = static_cast<size_t>(py) * static_cast<size_t>(resolution) + static_cast<size_t>(px);
                    triBuf[idx] = static_cast<int32_t>(t);
                    b0Buf[idx] = clamp01(w0);
                    b1Buf[idx] = clamp01(w1);
                }
            }
        }
    }

    // Compute world scale for SDF AO ray distance
    AABB bb;
    for (const auto& p : uvMesh.positions) bb.expand(p);
    float worldScale = std::max(length(bb.hi - bb.lo), 0.1f);

    // 2. Parallel deterministic procedural PBR synthesis (row-partitioned, zero shared writes!)
    std::array<ae::surf::SurfProgram256, 10> presetTable{};
    const uint16_t seed16 = static_cast<uint16_t>(seed & 0xFFFFu);
    for (uint8_t mId = 0u; mId < 10u; ++mId) {
        presetTable[mId] = ae::surf::makeLegacyPhysicalPreset(mId, seed16);
    }

    int requestedThreads = (numThreads <= 0)
        ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
        : numThreads;
    int nThreads = std::clamp(requestedThreads, 1, std::min(resolution, 64));
    std::vector<size_t> filledPerThread(nThreads, 0);
    std::vector<uint8_t> emissivePerThread(nThreads, 0);

    {
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (int tid = 0; tid < nThreads; ++tid) {
            workers.emplace_back([&, tid]() {
                int yStart = (tid * resolution) / nThreads;
                int yEnd   = ((tid + 1) * resolution) / nThreads;
                size_t filled = 0;
                uint8_t anyEm = 0;

                for (int py = yStart; py < yEnd; ++py) {
                    for (int px = 0; px < resolution; ++px) {
                        size_t idx = static_cast<size_t>(py) * static_cast<size_t>(resolution) + static_cast<size_t>(px);
                        int32_t t = triBuf[idx];
                        if (t < 0) continue;
                        filled++;

                        uint32_t i0 = uvMesh.indices[3*t], i1 = uvMesh.indices[3*t+1], i2 = uvMesh.indices[3*t+2];
                        float w0 = b0Buf[idx], w1 = b1Buf[idx];
                        float w2 = clamp01(1.0f - w0 - w1);
                        float ws = w0 + w1 + w2;
                        if (ws > 1e-6f) { w0 /= ws; w1 /= ws; w2 /= ws; }

                        Vec3 p = uvMesh.positions[i0] * w0 + uvMesh.positions[i1] * w1 + uvMesh.positions[i2] * w2;
                        Vec3 n = normalize(uvMesh.normals[i0] * w0 + uvMesh.normals[i1] * w1 + uvMesh.normals[i2] * w2);
                        Vec3 tDir = normalize(
                            Vec3{uvMesh.tangents[i0].x, uvMesh.tangents[i0].y, uvMesh.tangents[i0].z} * w0 +
                            Vec3{uvMesh.tangents[i1].x, uvMesh.tangents[i1].y, uvMesh.tangents[i1].z} * w1 +
                            Vec3{uvMesh.tangents[i2].x, uvMesh.tangents[i2].y, uvMesh.tangents[i2].z} * w2);
                        const float tHand = (uvMesh.tangents[i0].w < 0.0f) ? -1.0f : 1.0f;
                        const Vec4 tanInterp{tDir.x, tDir.y, tDir.z, tHand};
                        float curv = uvMesh.curvature[i0] * w0 + uvMesh.curvature[i1] * w1 + uvMesh.curvature[i2] * w2;

                        // Exact SDF material tag at texel world point (zero triangle-vertex blur across material boundaries!)
                        uint8_t matId = uvMesh.materialIds[i0];
                        if (!sdfNodes.empty()) {
                            matId = evalSdfGraph(sdfNodes, p).materialId;
                        }
                        float ao = computeSdfAO(sdfNodes, p, n, worldScale);
                        float thick = computeSdfThickness(sdfNodes, p, n, worldScale);
                        MatPbrOut mp = evalProceduralMaterial(presetTable, matId, p, n, tanInterp, curv, ao, thick);

                        tex.albedo[3*idx + 0] = toByte(linearToSrgb(mp.albedoLinear.x));
                        tex.albedo[3*idx + 1] = toByte(linearToSrgb(mp.albedoLinear.y));
                        tex.albedo[3*idx + 2] = toByte(linearToSrgb(mp.albedoLinear.z));

                        tex.normal[3*idx + 0] = toByte(mp.normalTS.x * 0.5f + 0.5f);
                        tex.normal[3*idx + 1] = toByte(mp.normalTS.y * 0.5f + 0.5f);
                        tex.normal[3*idx + 2] = toByte(mp.normalTS.z * 0.5f + 0.5f);

                        tex.orm[3*idx + 0] = toByte(ao);
                        tex.orm[3*idx + 1] = toByte(mp.roughness);
                        tex.orm[3*idx + 2] = toByte(mp.metallic);

                        if (mp.emissiveLinear.x > 0.01f || mp.emissiveLinear.y > 0.01f || mp.emissiveLinear.z > 0.01f) {
                            anyEm = 1;
                            tex.emissive[3*idx + 0] = toByte(linearToSrgb(clamp01(mp.emissiveLinear.x)));
                            tex.emissive[3*idx + 1] = toByte(linearToSrgb(clamp01(mp.emissiveLinear.y)));
                            tex.emissive[3*idx + 2] = toByte(linearToSrgb(clamp01(mp.emissiveLinear.z)));
                        }
                    }
                }
                filledPerThread[tid] = filled;
                emissivePerThread[tid] = anyEm;
            });
        }
        for (auto& w : workers) w.join();
    }

    size_t totalFilled = 0;
    for (int tid = 0; tid < nThreads; ++tid) {
        totalFilled += filledPerThread[tid];
        if (emissivePerThread[tid]) tex.hasEmissive = true;
    }
    tex.uvCoverage = static_cast<float>(totalFilled) / static_cast<float>(std::max<size_t>(nPix, 1));

    // 3. Deterministic 4-pass UV gutter dilation (eliminates mipmap/bilinear seam bleeding!)
    std::vector<uint8_t> mask(nPix, 0);
    for (size_t i = 0; i < nPix; ++i) if (triBuf[i] >= 0) mask[i] = 1;

    std::vector<uint8_t> nextMask = mask;
    std::vector<uint8_t> nextAlb = tex.albedo, nextNrm = tex.normal, nextOrm = tex.orm, nextEm = tex.emissive;

    for (int pass = 0; pass < 4; ++pass) {
        static constexpr int dx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
        static constexpr int dy[8] = { 0, 0,-1, 1, -1,-1,  1, 1};
        for (int py = 0; py < resolution; ++py) {
            for (int px = 0; px < resolution; ++px) {
                size_t idx = static_cast<size_t>(py) * resolution + px;
                if (mask[idx]) continue;
                int cnt = 0;
                int sa[3]={0,0,0}, sn[3]={0,0,0}, so[3]={0,0,0}, se[3]={0,0,0};
                for (int d = 0; d < 8; ++d) {
                    int nx = px + dx[d], ny = py + dy[d];
                    if (nx < 0 || nx >= resolution || ny < 0 || ny >= resolution) continue;
                    size_t ni = static_cast<size_t>(ny) * resolution + nx;
                    if (!mask[ni]) continue;
                    for (int c = 0; c < 3; ++c) {
                        sa[c] += tex.albedo[3*ni + c];
                        sn[c] += tex.normal[3*ni + c];
                        so[c] += tex.orm[3*ni + c];
                        se[c] += tex.emissive[3*ni + c];
                    }
                    cnt++;
                }
                if (cnt > 0) {
                    nextMask[idx] = 1;
                    for (int c = 0; c < 3; ++c) {
                        nextAlb[3*idx + c] = static_cast<uint8_t>(sa[c] / cnt);
                        nextNrm[3*idx + c] = static_cast<uint8_t>(sn[c] / cnt);
                        nextOrm[3*idx + c] = static_cast<uint8_t>(so[c] / cnt);
                        nextEm[3*idx + c]  = static_cast<uint8_t>(se[c] / cnt);
                    }
                }
            }
        }
        mask = nextMask;
        tex.albedo = nextAlb; tex.normal = nextNrm; tex.orm = nextOrm; tex.emissive = nextEm;
    }

    auto t1 = Clock::now();
    tex.bakeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return tex;
}

std::vector<uint8_t> encodePngRgb8(const uint8_t* rgb, int w, int h) {
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(w) * h);
    auto cb = [](void* ctx, void* data, int size) {
        auto* vec = static_cast<std::vector<uint8_t>*>(ctx);
        const auto* p = static_cast<const uint8_t*>(data);
        vec->insert(vec->end(), p, p + size);
    };
    stbi_write_png_compression_level = 6;
    stbi_write_png_to_func(cb, &out, w, h, 3, rgb, w * 3);
    return out;
}

bool writePngRgb8(const std::string& path, const uint8_t* rgb, int w, int h) {
    stbi_write_png_compression_level = 6;
    return stbi_write_png(path.c_str(), w, h, 3, rgb, w * 3) != 0;
}

std::vector<uint8_t> encodePngRgba8(const uint8_t* rgba8, uint32_t width, uint32_t height) {
    if (!rgba8 || width == 0u || height == 0u) return {};
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(width) * height * 2u);
    auto cb = [](void* ctx, void* data, int size) {
        auto* vec = static_cast<std::vector<uint8_t>*>(ctx);
        const auto* p = static_cast<const uint8_t*>(data);
        vec->insert(vec->end(), p, p + size);
    };
    stbi_write_png_compression_level = 6;
    stbi_write_png_to_func(cb, &out, static_cast<int>(width), static_cast<int>(height),
                           4, rgba8, static_cast<int>(width) * 4);
    return out;
}

bool writePngRgba8(const std::string& filePath, const uint8_t* rgba8, uint32_t width, uint32_t height) {
    if (!rgba8 || width == 0u || height == 0u) return false;
    stbi_write_png_compression_level = 6;
    return stbi_write_png(filePath.c_str(), static_cast<int>(width), static_cast<int>(height),
                          4, rgba8, static_cast<int>(width) * 4) != 0;
}

} // namespace ae::geo
