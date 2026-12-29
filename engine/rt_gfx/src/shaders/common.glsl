#ifndef AE_RT_GFX_COMMON_GLSL
#define AE_RT_GFX_COMMON_GLSL

#extension GL_EXT_ray_query : require
#extension GL_EXT_scalar_block_layout : require

const float PI = 3.14159265359;
const float INV_PI = 0.31830988618;

// Engine-neutral surface transport classes matching types.hpp
const uint SURFACE_OPAQUE       = 0u;
const uint SURFACE_EMISSIVE     = 1u;
const uint SURFACE_TRANSMISSIVE = 2u;
const uint SURFACE_LIQUID       = 3u;

// Material flags matching types.hpp
const uint MAT_FLAG_NONE         = 0u;
const uint MAT_FLAG_DOUBLE_SIDED = 1u;
const uint MAT_FLAG_ALPHA_MASK   = 2u;
const uint MAT_FLAG_UNLIT        = 4u;

// Engine-neutral procedural micro-surface pattern modes matching types.hpp
const uint PATTERN_NONE           = 0u;
const uint PATTERN_PANEL_GRAIN    = 1u;
const uint PATTERN_WET_CRACKS     = 2u;
const uint PATTERN_DRIFT_SPARKLE  = 3u;
const uint PATTERN_CORRUGATED     = 4u;
const uint PATTERN_BRUSHED_METAL  = 5u;
const uint PATTERN_DIAGONAL_BAND  = 6u;
const uint PATTERN_PERFORATED     = 7u;
const uint PATTERN_LINEAR_GRAIN   = 8u;
const uint PATTERN_STRATA_ROCK    = 9u;
const uint PATTERN_GRID_TILE      = 10u;
const uint PATTERN_WOVEN_CHECK    = 11u;
const uint PATTERN_WOVEN_BORDER   = 12u;
const uint PATTERN_MICRO_WEAVE    = 13u;
const uint PATTERN_ORGANIC_VEIN   = 14u;
const uint PATTERN_FOIL_BANDS     = 15u;
const uint PATTERN_RIPPLE_LIQUID  = 16u;
const uint PATTERN_WEATHERED_COAT = 17u;

struct PbrMaterialDesc {
    vec4 baseColor;      // rgb tint multiplier, a=reserved
    vec4 secondaryColor; // rgb secondary/absorption/pattern tint, a=shadowTransmittance
    vec4 pbrParams;      // x=roughness, y=metallic, z=ior, w=emissiveScale
    vec4 patternParams;  // x=scale, y=bumpStrength, z=detailMix, w=aux
    uint surfaceClass;
    uint pattern;
    uint flags;
    uint pad0;
};

struct Vertex {
    vec3 pos;
    float u;
    vec3 norm;
    float v;
    vec4 color;
    uint matId;
    float roughScale;
    float metalScale;
    float auxParam;
};

struct Light {
    vec3 pos;
    float radius;
    vec3 dir;
    float range;
    vec3 color;
    float intensity;
    float cosInner;
    float cosOuter;
    uint type;       // 0=point, 1=spot, 2=area, 3=directional
    float volumetric;
    vec2 areaSize;
    vec2 pad;
};

struct VolumeZone {
    vec3 boxMin;
    float density;
    vec3 boxMax;
    float noiseScale;
    vec3 scatterColor;
    float heightFalloff;
    vec3 flowDir;
    uint style;      // 0=low haze, 1=rising wisps, 2=drifting particulate haze
};

struct FrameUBOData {
    vec4 camPos;        // xyz, fovRad
    vec4 camForward;    // xyz, orthoSize
    vec4 camRight;      // xyz, aspect
    vec4 camUp;         // xyz, timeSec
    vec4 skyZenith;     // rgb, fogDensity
    vec4 skyHorizon;    // rgb, exposure
    vec4 ambientColor;  // rgb, bloomStrength
    vec4 fogColor;      // rgb, bloomThreshold
    vec4 clipPlane;     // xyz, w
    vec4 vpRect;        // minX, minY, maxX, maxY in pixels
    vec4 miscParams;    // x=creaseStrength, y=particleIntensity, z=vignette, w=liquidRefHeight
    uvec4 counts;       // x=width, y=height, z=lightCount, w=zoneCount
    uvec4 quality;      // x=giRays, y=shadowSamples, z=volSteps, w=frameIndex
    vec4 temporalParams;// x=jitterX, y=jitterY, z=giAlpha, w=taaAlpha
    uvec4 viewFlags;    // x=scissorOnly, y=enableTemporal, z=resetHistory, w=materialCount
    vec4 prevCamPos;    // xyz, prevFovRad
    vec4 prevCamFwd;    // xyz, prevOrthoSize
    vec4 prevCamRight;  // xyz, prevAspect
    vec4 prevCamUp;     // xyz, prevScissorOnly
    vec4 prevVpRect;    // prev viewport minX, minY, maxX, maxY
    vec4 liquidAbsorb;  // rgb absorption, w=zNear
    vec4 liquidScatter; // rgb in-scatter, w=zFar
    vec4 liquidCaustic; // rgb caustic color, w=aaSamples
    vec4 particleColor; // rgb atmospheric streak color, w=pad
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;
layout(set = 0, binding = 1, scalar) readonly buffer VerticesBuf { Vertex verts[]; };
layout(set = 0, binding = 2, scalar) readonly buffer IndicesBuf { uint indices[]; };
layout(set = 0, binding = 3, std140) uniform FrameUBO { FrameUBOData ubo; };
layout(set = 0, binding = 4, scalar) readonly buffer LightsBuf { Light lights[]; };
layout(set = 0, binding = 5, scalar) readonly buffer VolumesBuf { VolumeZone zones[]; };
layout(set = 0, binding = 6, scalar) readonly buffer MaterialsBuf { PbrMaterialDesc materials[]; };

layout(set = 0, binding = 7, rgba32f) uniform image2D gPosDepth;
layout(set = 0, binding = 8, rgba16f) uniform image2D gNormRough;
layout(set = 0, binding = 9, rgba16f) uniform image2D gAlbedoMetal;
layout(set = 0, binding = 10, rgba16f) uniform image2D gEmitMat;
layout(set = 0, binding = 11, rgba16f) uniform image2D giPing;
layout(set = 0, binding = 12, rgba16f) uniform image2D giPong;
layout(set = 0, binding = 13, rgba16f) uniform image2D hdrColor;
layout(set = 0, binding = 14, rgba16f) uniform image2D bloomMip0;
layout(set = 0, binding = 15, rgba16f) uniform image2D bloomMip1;
layout(set = 0, binding = 16, rgba16f) uniform image2D bloomMip2;
layout(set = 0, binding = 17, rgba16f) uniform image2D bloomMip3;
layout(set = 0, binding = 18, rgba8) uniform writeonly image2D outRgba8;
layout(set = 0, binding = 19, scalar) buffer StatsBuf { uint nanInfCount; };

// Temporal SVGF + Reprojection TAA History Buffers
layout(set = 0, binding = 20, rgba32f) uniform image2D prevPosDepth;
layout(set = 0, binding = 21, rgba16f) uniform image2D prevNormRough;
layout(set = 0, binding = 22, rgba16f) uniform image2D giHistPrev;
layout(set = 0, binding = 23, rgba16f) uniform image2D giHistOut;
layout(set = 0, binding = 24, rgba16f) uniform image2D hdrHistPrev;
layout(set = 0, binding = 25, rgba16f) uniform image2D hdrHistOut;

PbrMaterialDesc fetchMaterialDesc(uint matId) {
    uint maxIdx = max(ubo.viewFlags.w, 1u) - 1u;
    return materials[min(matId, maxIdx)];
}

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint seedPixel(uvec2 px, uint frameIdx, uint salt) {
    return pcgHash(px.x + pcgHash(px.y + pcgHash(frameIdx * 131u + salt)));
}

float rand01(inout uint rng) {
    rng = pcgHash(rng);
    return float(rng & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

vec2 sampleR2(uint idx, vec2 spatialShift) {
    const vec2 a = vec2(0.7548776662466927, 0.5698402909980532);
    return fract(spatialShift + float(idx) * a);
}

vec2 pixelBlueShift(uvec2 px, uint salt) {
    uint h1 = pcgHash(px.x * 1664525u + px.y * 1013904223u + salt * 374761393u);
    uint h2 = pcgHash(h1 ^ 0x9E3779B9u);
    return vec2(float(h1 & 0x00FFFFFFu), float(h2 & 0x00FFFFFFu)) * (1.0 / 16777216.0);
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float noise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0, 0, 0));
    float n100 = hash31(i + vec3(1, 0, 0));
    float n010 = hash31(i + vec3(0, 1, 0));
    float n110 = hash31(i + vec3(1, 1, 0));
    float n001 = hash31(i + vec3(0, 0, 1));
    float n101 = hash31(i + vec3(1, 0, 1));
    float n011 = hash31(i + vec3(0, 1, 1));
    float n111 = hash31(i + vec3(1, 1, 1));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

float fbm3D(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * noise3D(p);
        p = p * 2.03 + vec3(17.1, 31.7, 11.3);
        a *= 0.5;
    }
    return v;
}

float voronoiEdge2D(vec2 x) {
    vec2 n = floor(x);
    vec2 f = fract(x);
    float md1 = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 o = vec2(hash31(vec3(n + g, 1.7)), hash31(vec3(n + g, 9.2)));
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    return sqrt(md2) - sqrt(md1);
}

void buildOrthonormalBasis(vec3 n, out vec3 t, out vec3 b) {
    vec3 up = abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

vec3 sampleCosineHemisphere(vec3 n, float u1, float u2) {
    float r = sqrt(u1);
    float phi = 2.0 * PI * u2;
    vec3 t, b;
    buildOrthonormalBasis(n, t, b);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

void computeCameraRay(vec2 pixelCoord, out vec3 ro, out vec3 rd) {
    vec2 projMin, projSize;
    if (ubo.viewFlags.x != 0u) {
        projMin = vec2(0.0);
        projSize = vec2(ubo.counts.xy);
    } else {
        projMin = ubo.vpRect.xy;
        projSize = max(vec2(1.0), ubo.vpRect.zw - ubo.vpRect.xy);
    }
    vec2 uv = (pixelCoord - projMin) / projSize;
    vec2 ndc = uv * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float aspect = projSize.x / projSize.y;
    float tanHalfFov = tan(ubo.camPos.w * 0.5);
    vec3 fwd = ubo.camForward.xyz;
    vec3 right = ubo.camRight.xyz;
    vec3 up = ubo.camUp.xyz;
    if (ubo.camForward.w > 0.001) {
        float h = ubo.camForward.w;
        ro = ubo.camPos.xyz + right * (ndc.x * h * aspect) + up * (ndc.y * h);
        rd = normalize(fwd);
    } else {
        ro = ubo.camPos.xyz;
        rd = normalize(fwd + right * (ndc.x * aspect * tanHalfFov) + up * (ndc.y * tanHalfFov));
    }
}

bool reprojectToPrevPixel(vec3 worldPos, out vec2 prevPixel) {
    vec3 rel = worldPos - ubo.prevCamPos.xyz;
    vec3 fwd = ubo.prevCamFwd.xyz;
    vec3 right = ubo.prevCamRight.xyz;
    vec3 up = ubo.prevCamUp.xyz;

    float z = dot(rel, fwd);
    if (z <= 0.05) return false;

    vec2 projMin, projSize;
    if (ubo.prevCamUp.w > 0.5) {
        projMin = vec2(0.0);
        projSize = vec2(ubo.counts.xy);
    } else {
        projMin = ubo.prevVpRect.xy;
        projSize = max(vec2(1.0), ubo.prevVpRect.zw - ubo.prevVpRect.xy);
    }
    float aspect = projSize.x / projSize.y;
    vec2 ndc;
    if (ubo.prevCamFwd.w > 0.001) {
        float h = ubo.prevCamFwd.w;
        ndc.x = dot(rel, right) / (h * aspect);
        ndc.y = dot(rel, up) / h;
    } else {
        float tanHalf = tan(ubo.prevCamPos.w * 0.5);
        ndc.x = dot(rel, right) / (z * aspect * tanHalf);
        ndc.y = dot(rel, up) / (z * tanHalf);
    }
    vec2 uv = vec2(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
    prevPixel = projMin + uv * projSize;
    return (prevPixel.x >= 0.5 && prevPixel.x <= float(ubo.counts.x) - 0.5 &&
            prevPixel.y >= 0.5 && prevPixel.y <= float(ubo.counts.y) - 0.5);
}

struct HitSurface {
    vec3 pos;
    vec3 geoNorm;
    vec3 shadeNorm;
    vec2 uv;
    vec4 color;
    uint matId;
    float roughScale;
    float metalScale;
    float auxParam;
    float t;
    bool hit;
};

float computePhysicalAttenuation(float dist, float range, float radius) {
    if (range > 0.0 && dist >= range) return 0.0;
    float rMin = max(radius, 0.05);
    float invSq = 1.0 / max(dist * dist, rMin * rMin);
    if (range > 0.0) {
        float ratio = dist / range;
        float r2 = ratio * ratio;
        float win = clamp(1.0 - r2 * r2, 0.0, 1.0);
        return invSq * win * win;
    }
    return invSq;
}

HitSurface fetchTriangleSurfaceRaw(uint primIdx, vec2 bary, vec3 ro, vec3 rd, float hitT, out bool backfacing) {
    HitSurface s;
    s.hit = true;
    s.t = hitT;
    uint i0 = indices[primIdx * 3u + 0u];
    uint i1 = indices[primIdx * 3u + 1u];
    uint i2 = indices[primIdx * 3u + 2u];
    Vertex v0 = verts[i0];
    Vertex v1 = verts[i1];
    Vertex v2 = verts[i2];
    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;
    s.pos = v0.pos * w0 + v1.pos * w1 + v2.pos * w2;
    vec3 n = normalize(v0.norm * w0 + v1.norm * w1 + v2.norm * w2);
    backfacing = (dot(n, rd) > 0.0);
    if (backfacing) n = -n;
    s.geoNorm = n;
    s.shadeNorm = n;
    s.uv = vec2(v0.u * w0 + v1.u * w1 + v2.u * w2, v0.v * w0 + v1.v * w1 + v2.v * w2);
    s.color = v0.color * w0 + v1.color * w1 + v2.color * w2;
    s.matId = v0.matId;
    s.roughScale = v0.roughScale;
    s.metalScale = v0.metalScale;
    s.auxParam = v0.auxParam;
    return s;
}

bool surfaceRejectedByClipOrMaterial(HitSurface s, bool backfacing) {
    // Optional world clip plane: dot(pos, clipPlane.xyz) + clipPlane.w < 0 discarded
    if (dot(ubo.clipPlane.xyz, ubo.clipPlane.xyz) > 1e-10) {
        if (dot(s.pos, ubo.clipPlane.xyz) + ubo.clipPlane.w < 0.0) {
            return true;
        }
    }
    PbrMaterialDesc md = fetchMaterialDesc(s.matId);
    // Backface culling when MAT_FLAG_DOUBLE_SIDED is not set
    if (backfacing && (md.flags & MAT_FLAG_DOUBLE_SIDED) == 0u) {
        return true;
    }
    // Alpha-mask discard using baseColor.a * vertex.color.a against patternParams.w cutoff
    if ((md.flags & MAT_FLAG_ALPHA_MASK) != 0u) {
        float cutoff = (md.patternParams.w > 0.0) ? md.patternParams.w : 0.5;
        float alpha = md.baseColor.a * s.color.a;
        if (alpha < cutoff) {
            return true;
        }
    }
    return false;
}

HitSurface traceRayFirst(vec3 ro, vec3 rd, float tMin, float tMax) {
    HitSurface res;
    res.hit = false;
    res.t = tMax;
    float tCur = tMin;
    for (int step = 0; step < 16; ++step) {
        if (tCur >= tMax) break;
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, 0xFF, ro, tCur, rd, tMax);
        while (rayQueryProceedEXT(rq)) {}
        if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
            break;
        }
        uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        float t = rayQueryGetIntersectionTEXT(rq, true);
        bool backfacing = false;
        HitSurface cand = fetchTriangleSurfaceRaw(prim, bary, ro, rd, t, backfacing);
        if (surfaceRejectedByClipOrMaterial(cand, backfacing)) {
            tCur = t + max(1e-4, t * 1e-4);
            continue;
        }
        return cand;
    }
    return res;
}

// Shadow ray that respects clip planes, alpha-mask, double-sided flags, and transmissive/liquid surfaces
float traceShadowVisibility(vec3 ro, vec3 rd, float maxDist) {
    float tCur = 0.015;
    float vis = 1.0;
    for (int step = 0; step < 8; ++step) {
        if (tCur >= maxDist - 0.02) break;
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, 0xFF, ro, tCur, rd, maxDist - 0.02);
        while (rayQueryProceedEXT(rq)) {}
        if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionTriangleEXT) {
            return vis;
        }
        uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        float hitT = rayQueryGetIntersectionTEXT(rq, true);
        bool backfacing = false;
        HitSurface cand = fetchTriangleSurfaceRaw(prim, bary, ro, rd, hitT, backfacing);
        if (surfaceRejectedByClipOrMaterial(cand, backfacing)) {
            tCur = hitT + max(1e-4, hitT * 1e-4);
            continue;
        }
        PbrMaterialDesc md = fetchMaterialDesc(cand.matId);
        if (md.surfaceClass == SURFACE_TRANSMISSIVE || md.surfaceClass == SURFACE_LIQUID) {
            vis *= clamp(md.secondaryColor.a, 0.1, 0.98);
            tCur = hitT + 0.04;
        } else {
            return 0.0;
        }
    }
    return vis;
}

#endif
