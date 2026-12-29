#ifndef AE_RT_GFX_MATERIALS_GLSL
#define AE_RT_GFX_MATERIALS_GLSL

#include "common.glsl"

struct PbrMaterial {
    vec3 albedo;
    vec3 normal;
    float roughness;
    float metallic;
    vec3 emissive;
};

vec3 perturbNormalFromGrad(vec3 n, vec3 p, float scale, float strength) {
    float e = 0.015;
    float f0 = fbm3D(p * scale);
    float fx = fbm3D((p + vec3(e, 0.0, 0.0)) * scale) - f0;
    float fy = fbm3D((p + vec3(0.0, e, 0.0)) * scale) - f0;
    float fz = fbm3D((p + vec3(0.0, 0.0, e)) * scale) - f0;
    vec3 grad = vec3(fx, fy, fz) / e;
    grad -= n * dot(grad, n);
    return normalize(n - grad * strength);
}

PbrMaterial evaluateProceduralMaterial(HitSurface h, float timeSec) {
    PbrMaterialDesc md = fetchMaterialDesc(h.matId);

    PbrMaterial m;
    m.albedo = h.color.rgb * md.baseColor.rgb;
    m.normal = h.geoNorm;
    m.roughness = clamp(md.pbrParams.x * h.roughScale, 0.03, 0.98);
    m.metallic = (h.metalScale >= 0.0) ? clamp(h.metalScale, 0.0, 1.0) : clamp(md.pbrParams.y, 0.0, 1.0);
    m.emissive = vec3(0.0);

    vec3 p = h.pos;
    vec3 n = h.geoNorm;
    float pScale = max(md.patternParams.x, 0.01);
    float bumpStr = md.patternParams.y;
    float detailMix = md.patternParams.z;
    float patternAux = md.patternParams.w;
    // Offset procedural domain by patternParams.w when non-zero (neutral at 0.0)
    vec3 pDom = p + vec3(patternAux * 3.17, 0.0, patternAux * 1.93);

    if (md.surfaceClass == SURFACE_EMISSIVE) {
        m.albedo = m.albedo * 0.25;
        m.roughness = clamp(md.pbrParams.x, 0.04, 0.95);
        m.metallic = 0.0;
        m.emissive = h.color.rgb * max(0.0, h.color.a) * max(md.pbrParams.w, 0.0);
        return m;
    }

    uint pat = md.pattern;
    if (pat == PATTERN_PANEL_GRAIN) {
        float grain = fbm3D(pDom * 3.8 * pScale);
        float fine = noise3D(pDom * 26.0 * pScale);
        vec2 panelCoord = (abs(n.y) > 0.7) ? pDom.xz : vec2(pDom.x + pDom.z, pDom.y);
        vec2 cell = fract(panelCoord * 0.52 * pScale);
        float seam = smoothstep(0.012, 0.026, min(cell.x, 1.0 - cell.x)) *
                     smoothstep(0.012, 0.026, min(cell.y, 1.0 - cell.y));
        float tie = 1.0;
        if (abs(n.y) < 0.5) {
            vec2 tc = abs(cell - vec2(0.5, 0.5));
            tie = smoothstep(0.020, 0.038, length(tc - vec2(0.28, 0.24)));
        }
        float refH = (ubo.miscParams.w > -99.0) ? ubo.miscParams.w : 0.0;
        float damp = mix(0.70, 1.0, smoothstep(0.0, 0.55, p.y - refH));
        m.albedo *= (0.82 + 0.20 * grain + 0.06 * fine) * mix(0.62, 1.0, seam) * mix(0.58, 1.0, tie) * damp;
        m.roughness = clamp((md.pbrParams.x + 0.18 * (1.0 - grain) - 0.14 * (1.0 - damp)) * h.roughScale, 0.24, 0.94);
        m.normal = perturbNormalFromGrad(n, pDom, 14.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_WET_CRACKS) {
        float agg = noise3D(p * 38.0 * pScale);
        float blotch = fbm3D(p * 0.85 * pScale);
        float crackD = voronoiEdge2D(p.xz * 0.55 * pScale + vec2(fbm3D(p * 1.3 * pScale) * 0.35));
        float crack = smoothstep(0.010, 0.046, crackD);
        float wetMask = smoothstep(0.46, 0.62, fbm3D(vec3(p.xz * 0.30 * pScale, 3.1)));
        float stripe = 0.0;
        if (h.auxParam > 0.5) {
            float dash = step(0.42, fract(p.x * 0.24));
            stripe = smoothstep(0.14, 0.08, abs(p.z)) * dash * (0.60 + 0.40 * blotch);
        }
        vec3 baseCol = m.albedo * (0.68 + 0.32 * agg + 0.14 * blotch) * mix(0.22, 1.0, crack);
        baseCol = mix(baseCol, md.secondaryColor.rgb, stripe * detailMix);
        m.albedo = mix(baseCol, baseCol * 0.36, wetMask);
        m.roughness = mix(md.pbrParams.x, 0.032, wetMask) * mix(1.0, 1.2, 1.0 - crack);
        m.metallic = mix(0.02, 0.10, wetMask);
        m.normal = mix(perturbNormalFromGrad(n, p, 20.0 * pScale, bumpStr), n, wetMask * 0.92);
    }
    else if (pat == PATTERN_DRIFT_SPARKLE) {
        float drift = fbm3D(p * 0.85 * pScale + vec3(0.0, 0.0, p.x * 0.25));
        float sparkle = pow(noise3D(p * 52.0 * pScale), 11.0);
        m.albedo = m.albedo * (0.84 + 0.16 * drift) + md.secondaryColor.rgb * sparkle;
        m.roughness = clamp((md.pbrParams.x - 0.35 * sparkle) * h.roughScale, 0.20, 0.92);
        m.normal = perturbNormalFromGrad(n, p * vec3(1.0, 1.0, 1.5), 2.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_CORRUGATED) {
        float oxid = smoothstep(0.30, 0.68, fbm3D(p * 2.1 * pScale + vec3(0.0, p.y * 0.8, 0.0)) + h.auxParam * 0.25);
        float rib = sin((p.x + p.z) * 26.0 * pScale) * 0.5 + 0.5;
        vec3 metalCol = m.albedo * (0.82 + 0.24 * rib);
        vec3 oxidCol = md.secondaryColor.rgb * (0.75 + 0.40 * noise3D(p * 14.0 * pScale));
        m.albedo = mix(metalCol, oxidCol, oxid);
        m.roughness = mix(md.pbrParams.x, 0.86, oxid);
        m.metallic = mix(md.pbrParams.y, 0.10, oxid);
        m.normal = perturbNormalFromGrad(n, p, 12.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_BRUSHED_METAL) {
        float brush = noise3D(p * vec3(46.0, 4.0, 46.0) * pScale);
        float wear = smoothstep(0.72, 0.92, fbm3D(p * 3.2 * pScale));
        m.albedo = mix(m.albedo * (0.93 + 0.09 * brush), m.albedo * 1.16 + vec3(0.04), wear * h.auxParam * 0.65);
        m.roughness = clamp((md.pbrParams.x + 0.10 * (1.0 - brush) - 0.06 * wear * h.auxParam) * h.roughScale, 0.10, 0.68);
        m.normal = perturbNormalFromGrad(n, p * vec3(3.0, 0.5, 3.0), 12.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_DIAGONAL_BAND) {
        float diag = fract((p.x + p.z) * 2.8 * pScale);
        float stripe = step(0.48, diag);
        float scuff = fbm3D(p * 6.5 * pScale);
        m.albedo = mix(md.secondaryColor.rgb, m.albedo, stripe) * (0.78 + 0.30 * scuff);
        m.roughness = md.pbrParams.x + 0.22 * (1.0 - scuff);
    }
    else if (pat == PATTERN_PERFORATED) {
        vec2 g = fract(p.xz * 9.5 * pScale);
        float filterW = clamp((h.t - 12.0) * 0.018, 0.0, 0.34);
        float barX = smoothstep(0.06 - filterW * 0.15, 0.13 + filterW, g.x) *
                     smoothstep(0.06 - filterW * 0.15, 0.13 + filterW, 1.0 - g.x);
        float barZ = smoothstep(0.06 - filterW * 0.15, 0.13 + filterW, g.y) *
                     smoothstep(0.06 - filterW * 0.15, 0.13 + filterW, 1.0 - g.y);
        float hole = mix(barX * barZ, 0.42, clamp((h.t - 14.0) * 0.045, 0.0, 0.72));
        float wet = smoothstep(0.42, 0.72, fbm3D(p * 1.6 * pScale));
        m.albedo = mix(m.albedo * 1.15, md.secondaryColor.rgb, hole * 0.84);
        m.metallic = mix(md.pbrParams.y, 0.15, hole);
        m.roughness = mix(mix(md.pbrParams.x, 0.12, wet), 0.88, hole);
        float bumpFade = 1.0 - clamp((h.t - 12.0) * 0.05, 0.0, 0.85);
        vec3 bump = vec3((g.x - 0.5) * hole * 0.22 * bumpFade, 0.0, (g.y - 0.5) * hole * 0.22 * bumpFade);
        m.normal = normalize(n + bump);
    }
    else if (pat == PATTERN_LINEAR_GRAIN) {
        float freq = 7.5 * pScale;
        float plankCoord = (abs(n.y) > 0.6) ? p.z * 3.6 : p.y * 4.2;
        float plankId = floor(plankCoord);
        float plankSeam = smoothstep(0.02, 0.055, min(fract(plankCoord), 1.0 - fract(plankCoord)));
        float warp = fbm3D(p * 2.2 + vec3(plankId * 3.7)) * 2.4;
        float ring = sin((p.x * freq + p.z * freq * 0.7 + warp * 3.5)) * 0.5 + 0.5;
        float tintVar = 0.86 + 0.26 * hash31(vec3(plankId, 4.1, 7.3));
        m.albedo = m.albedo * tintVar * mix(0.76, 1.14, ring) * mix(0.48, 1.0, plankSeam);
        m.roughness = clamp((md.pbrParams.x + 0.16 * (1.0 - ring)) * h.roughScale, 0.18, 0.88);
        m.normal = perturbNormalFromGrad(n, p * vec3(2.0, 1.0, 6.0), 3.0, bumpStr);
    }
    else if (pat == PATTERN_STRATA_ROCK) {
        float rawLayer = p.y * 2.35 * pScale + fbm3D(p * 0.55 * pScale) * 1.15;
        float shelf = smoothstep(0.18, 0.82, fract(rawLayer));
        float strata = mix(sin(p.y * 6.2 * pScale + fbm3D(p * 0.85 * pScale) * 2.2) * 0.5 + 0.5, shelf, 0.62);
        float cracks = voronoiEdge2D(vec2(p.x * 0.85 + p.z * 0.72, p.y * 1.65) * 0.92 * pScale);
        float crackMask = smoothstep(0.014, 0.085, cracks);
        float mineral = noise3D(p * 16.0 * pScale);
        vec3 baseRock = mix(m.albedo, md.secondaryColor.rgb, strata * 0.82) * (0.80 + 0.30 * mineral);
        baseRock = mix(baseRock, md.secondaryColor.rgb * 1.45, smoothstep(0.45, 0.90, n.y) * 0.35);
        m.albedo = baseRock * mix(0.32, 1.0, crackMask);
        m.roughness = mix(md.pbrParams.x, 0.58, mineral * crackMask);
        m.normal = perturbNormalFromGrad(n, p * vec3(1.15, 3.4, 1.15), 2.8 * pScale, bumpStr);
    }
    else if (pat == PATTERN_GRID_TILE) {
        vec2 tc = fract(p.xz * 1.85 * pScale);
        float grout = smoothstep(0.025, 0.05, min(tc.x, 1.0 - tc.x)) *
                      smoothstep(0.025, 0.05, min(tc.y, 1.0 - tc.y));
        float tileVar = 0.90 + 0.16 * hash31(vec3(floor(p.xz * 1.85 * pScale), 2.1));
        float damp = smoothstep(0.45, 0.80, fbm3D(p * 1.8 * pScale));
        m.albedo = m.albedo * tileVar * mix(0.55, 1.0, grout);
        m.roughness = clamp(mix(0.75, mix(md.pbrParams.x, 0.16, damp), grout) * h.roughScale, 0.12, 0.90);
        m.normal = perturbNormalFromGrad(n, p, 8.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_WOVEN_CHECK) {
        vec2 g = p.xz * 4.5 * pScale;
        float bx = step(0.5, fract(g.x));
        float bz = step(0.5, fract(g.y));
        float fineX = step(0.88, fract(g.x * 2.0));
        float fineZ = step(0.88, fract(g.y * 2.0));
        vec3 c0 = m.albedo;
        vec3 c1 = mix(m.albedo, md.secondaryColor.rgb, 0.45);
        vec3 c2 = md.secondaryColor.rgb;
        vec3 c3 = mix(m.albedo, vec3(0.90), 0.55);
        vec3 col = mix(mix(c0, c1, bx), mix(c2, c3, bx), bz);
        col = mix(col, c3, max(fineX, fineZ) * 0.35);
        float weave = 0.90 + 0.16 * noise3D(p * 42.0 * pScale);
        m.albedo = col * weave;
    }
    else if (pat == PATTERN_WOVEN_BORDER) {
        float weave = sin(p.x * 45.0 * pScale) * sin(p.z * 45.0 * pScale) * 0.06;
        float border = smoothstep(0.06, 0.12, min(min(h.uv.x, 1.0 - h.uv.x), min(h.uv.y, 1.0 - h.uv.y)));
        m.albedo = m.albedo * (0.94 + weave) * mix(0.74, 1.0, border);
        m.normal = perturbNormalFromGrad(n, p, 26.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_MICRO_WEAVE) {
        float weave = fbm3D(p * 24.0 * pScale);
        m.albedo = m.albedo * (0.86 + 0.24 * weave);
        m.roughness = clamp(md.pbrParams.x * h.roughScale, 0.45, 0.96);
        m.normal = perturbNormalFromGrad(n, p, 22.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_ORGANIC_VEIN) {
        float vein = fbm3D(p * 18.0 * pScale);
        m.albedo = m.albedo * (0.76 + 0.44 * vein);
        m.roughness = clamp(md.pbrParams.x + 0.18 * (1.0 - vein), 0.20, 0.92);
        m.normal = perturbNormalFromGrad(n, p, 16.0 * pScale, bumpStr);
    }
    else if (pat == PATTERN_FOIL_BANDS) {
        float bandFade = 1.0 - clamp((h.t - 11.0) * 0.06, 0.0, 0.85);
        float band = smoothstep(0.88, 0.94, abs(sin(p.y * 38.0 * pScale + h.auxParam * 6.0))) * bandFade;
        m.albedo = mix(m.albedo * (0.85 + 0.22 * noise3D(p * 20.0)), md.secondaryColor.rgb, band * 0.65);
        m.roughness = mix(md.pbrParams.x, 0.28, band);
        m.metallic = band * 0.70;
    }
    else if (pat == PATTERN_RIPPLE_LIQUID) {
        vec2 wuv = pDom.xz * pScale;
        float t = timeSec * 1.25 + patternAux;
        float hx = cos(wuv.x * 3.1 + t * 1.35) * 0.018 + cos((wuv.x * 1.9 - wuv.y * 2.8) * 2.1 - t * 1.75) * 0.014;
        float hz = sin(wuv.y * 3.4 - t * 1.20) * 0.018 + sin((wuv.x * 2.7 + wuv.y * 2.1) * 1.9 + t * 1.55) * 0.014;
        float micro = (noise3D(vec3(wuv * 5.2, t * 0.55)) - 0.5) * 0.018;
        m.normal = normalize(n + vec3(hx + micro, 0.0, hz - micro));
        m.roughness = clamp(md.pbrParams.x, 0.03, 0.45);
        m.metallic = 0.0;
    }
    else if (pat == PATTERN_WEATHERED_COAT) {
        float dirt = smoothstep(0.55, 0.08, p.y) * (0.5 + 0.5 * fbm3D(pDom * 4.0 * pScale));
        float scratch = smoothstep(0.76, 0.90, fbm3D(pDom * 9.0 * pScale));
        vec3 col = mix(m.albedo, md.secondaryColor.rgb, dirt * 0.55);
        col = mix(col, vec3(0.58, 0.60, 0.63), scratch * 0.25 * h.auxParam);
        m.albedo = col;
        m.roughness = mix(md.pbrParams.x, 0.82, dirt) * h.roughScale;
        m.metallic = mix(md.pbrParams.y, 0.10, dirt);
        m.normal = perturbNormalFromGrad(n, pDom, 12.0 * pScale, bumpStr);
    }
    // PATTERN_NONE: preserve unmodified physical base albedo/normal/roughness (zero unsolicited noise)

    return m;
}

float evaluateLiquidCaustics(vec2 xz, float timeSec) {
    vec2 p1 = xz * 1.65 + vec2(timeSec * 0.32, -timeSec * 0.24);
    vec2 p2 = xz * 2.15 + vec2(-timeSec * 0.28, timeSec * 0.36);
    float v1 = voronoiEdge2D(p1);
    float v2 = voronoiEdge2D(p2);
    float c1 = pow(clamp(1.0 - v1 * 2.6, 0.0, 1.0), 3.0);
    float c2 = pow(clamp(1.0 - v2 * 2.6, 0.0, 1.0), 3.0);
    return clamp((c1 + c2) * 0.85, 0.0, 1.8);
}

#endif
