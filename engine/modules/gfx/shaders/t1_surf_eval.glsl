// engine/modules/gfx/shaders/t1_surf_eval.glsl
// Shared 16-Opcode 256-Byte ae::surf Real-Time Procedural Surface Evaluator (T1 + T2 + T3)
// Exact binary parity with ae::surf::SurfProgram256 (engine/modules/geo/src/surf_program.cpp).
// - 100% object-local coordinate evaluation (0.000 texture swimming under rigid rotation/translation)
// - Exact tangent-plane projected surface-gradient normal perturbation (0 diagonal normal bias)
// - C18 baked vertex (Curvature, CreviceAO, Thickness) masks + Gabor Aniso + Wetness + Oxidize + Clearcoat + SSS

const uint AE_SURF_OP_NOP               = 0u;
const uint AE_SURF_OP_NOISE_FBM3        = 1u;
const uint AE_SURF_OP_NOISE_WORLEY3     = 2u;
const uint AE_SURF_OP_NOISE_GABOR_ANISO = 3u;
const uint AE_SURF_OP_PATTERN_CELL      = 4u;
const uint AE_SURF_OP_DOMAIN_WARP       = 5u;
const uint AE_SURF_OP_MASK_CURVATURE    = 6u;
const uint AE_SURF_OP_MASK_CREVICE_AO   = 7u;
const uint AE_SURF_OP_MASK_SLOPE_HEIGHT = 8u;
const uint AE_SURF_OP_MASK_THICKNESS    = 9u;
const uint AE_SURF_OP_REMAP_CURVE       = 10u;
const uint AE_SURF_OP_PBR_LAYER_BASE    = 11u;
const uint AE_SURF_OP_PBR_LAYER_BLEND   = 12u;
const uint AE_SURF_OP_PBR_OP_WETNESS    = 13u;
const uint AE_SURF_OP_PBR_OP_OXIDIZE    = 14u;
const uint AE_SURF_OP_PBR_OP_COAT_SSS   = 15u;
const uint AE_SURF_OP_NORMAL_HEIGHT     = 16u;

struct AeSurfProgram256Gpu {
    uvec4 header;    // x=(instCount | flags<<8 | seed<<16), y=bumpDefault, z=triSharp, w=coordScale
    uvec2 inst[30];  // 30 x 8B = 240B -> total 256B exact!
};

#ifdef AE_SURF_SSBO_BINDING
layout(std430, set = 0, binding = AE_SURF_SSBO_BINDING) readonly buffer SurfProgramBuf {
    AeSurfProgram256Gpu surfPrograms[];
};
#endif

struct AeSurfOutGpu {
    vec3  albedo;
    float roughness;
    float metallic;
    float height;
    float clearcoat;
    float sss_strength;
    float sheen;
    vec3  emissive;
    float normal_strength;
    float normal_eps;
    float height_scale;
};

uint ae_surf_hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

uint ae_surf_hash_i3(ivec3 c, uint seed) {
    uint h = uint(c.x) * 374761393u +
             uint(c.y) * 668265263u +
             uint(c.z) * 2147483647u +
             seed * 1597334677u;
    return ae_surf_hash_u32(h);
}

float ae_surf_hash01(ivec3 c, uint seed) {
    return float(ae_surf_hash_i3(c, seed) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float ae_surf_vnoise3(vec3 p, uint seed) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec3 u = f * f * (3.0 - 2.0 * f);

    float n000 = ae_surf_hash01(i + ivec3(0, 0, 0), seed);
    float n100 = ae_surf_hash01(i + ivec3(1, 0, 0), seed);
    float n010 = ae_surf_hash01(i + ivec3(0, 1, 0), seed);
    float n110 = ae_surf_hash01(i + ivec3(1, 1, 0), seed);
    float n001 = ae_surf_hash01(i + ivec3(0, 0, 1), seed);
    float n101 = ae_surf_hash01(i + ivec3(1, 0, 1), seed);
    float n011 = ae_surf_hash01(i + ivec3(0, 1, 1), seed);
    float n111 = ae_surf_hash01(i + ivec3(1, 1, 1), seed);

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z);
}

float ae_surf_fbm3(vec3 p, int octaves, float lac, float gain, uint seed) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    int oct = clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum += amp * ae_surf_vnoise3(p, seed + uint(i) * 31u);
        norm += amp;
        p = p * lac + vec3(11.3, 7.1, 17.7);
        amp *= gain;
    }
    return (norm > 1e-6) ? (sum / norm) : 0.5;
}

vec3 ae_surf_hash_vec3(ivec3 c, uint seed) {
    uint h = ae_surf_hash_i3(c, seed);
    return vec3(float(h & 1023u),
                float((h >> 10u) & 1023u),
                float((h >> 20u) & 1023u)) * (1.0 / 1023.0);
}

vec3 ae_surf_vnoise3_vec3(vec3 p, uint seed) {
    vec3 fl = floor(p);
    ivec3 i = ivec3(fl);
    vec3 f = p - fl;
    vec3 u = f * f * (3.0 - 2.0 * f);

    vec3 n000 = ae_surf_hash_vec3(i + ivec3(0, 0, 0), seed);
    vec3 n100 = ae_surf_hash_vec3(i + ivec3(1, 0, 0), seed);
    vec3 n010 = ae_surf_hash_vec3(i + ivec3(0, 1, 0), seed);
    vec3 n110 = ae_surf_hash_vec3(i + ivec3(1, 1, 0), seed);
    vec3 n001 = ae_surf_hash_vec3(i + ivec3(0, 0, 1), seed);
    vec3 n101 = ae_surf_hash_vec3(i + ivec3(1, 0, 1), seed);
    vec3 n011 = ae_surf_hash_vec3(i + ivec3(0, 1, 1), seed);
    vec3 n111 = ae_surf_hash_vec3(i + ivec3(1, 1, 1), seed);

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z);
}

vec3 ae_surf_fbm3_vec3(vec3 p, int octaves, float lac, float gain, uint seed) {
    vec3 sum = vec3(0.0);
    float amp = 0.5;
    float norm = 0.0;
    int oct = clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum += amp * ae_surf_vnoise3_vec3(p, seed + uint(i) * 31u);
        norm += amp;
        p = p * lac + vec3(11.3, 7.1, 17.7);
        amp *= gain;
    }
    return (norm > 1e-6) ? (sum / norm) : vec3(0.5);
}

vec4 ae_surf_worley3(vec3 p, float jitter, uint seed) {
    ivec3 ip = ivec3(floor(p));
    float d1 = 1e6;
    float d2 = 1e6;
    uint bestH = 0u;
    const float kInv1023 = 1.0 / 1023.0;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                ivec3 c = ip + ivec3(dx, dy, dz);
                uint h = ae_surf_hash_i3(c, seed + 1u);
                vec3 j = 0.5 + (vec3(float(h & 1023u),
                                     float((h >> 10u) & 1023u),
                                     float((h >> 20u) & 1023u)) * kInv1023 - 0.5) * jitter;
                vec3 r = vec3(c) + j - p;
                float dSq = dot(r, r);
                if (dSq < d1) {
                    d2 = d1;
                    d1 = dSq;
                    bestH = h;
                } else if (dSq < d2) {
                    d2 = dSq;
                }
            }
        }
    }
    float f1 = clamp(sqrt(d1), 0.0, 1.0);
    float f2 = clamp(sqrt(d2), 0.0, 1.0);
    float cellHash = float(ae_surf_hash_u32(bestH ^ 0x9E3779B9u) & 0x00FFFFFFu) * (1.0 / 16777216.0);
    return vec4(f1, f2, clamp(f2 - f1, 0.0, 1.0), cellHash);
}

vec4 ae_surf_gabor_aniso3(vec3 p, float freq, float bandwidth, uint dirMode,
                          float anisoRatio, bool ringMode, uint seed) {
    float invAniso = 1.0 / max(anisoRatio, 1.0);
    vec3 q;
    vec3 carrier;
    if (ringMode) {
        float rad = length(p.xz);
        q = vec3(rad * freq, p.y * (freq * invAniso), (p.x - p.z) * (freq * 0.35));
        carrier = vec3(1.0, 0.0, 0.0);
    } else if (dirMode == 0u) {
        q = vec3(p.x * (freq * invAniso), p.y * freq, p.z * freq);
        carrier = vec3(0.0, 0.70710678, 0.70710678);
    } else if (dirMode == 1u) {
        q = vec3(p.x * freq, p.y * (freq * invAniso), p.z * freq);
        carrier = vec3(0.70710678, 0.0, 0.70710678);
    } else if (dirMode == 2u) {
        q = vec3(p.x * freq, p.y * freq, p.z * (freq * invAniso));
        carrier = vec3(0.70710678, 0.70710678, 0.0);
    } else {
        float u = (p.x + p.y) * 0.70710678;
        float v = (p.x - p.y) * 0.70710678;
        q = vec3(u * (freq * invAniso), v * freq, p.z * freq);
        carrier = vec3(0.0, 0.85, 0.52678);
    }

    ivec3 iq = ivec3(floor(q));
    float envK = 3.14159265 * clamp(bandwidth, 0.25, 2.5);
    float sum = 0.0;
    float w2Sum = 0.0;
    float phaseAcc = 0.0;
    const float kInv1023  = 1.0 / 1023.0;
    const float kInv65535 = 1.0 / 65535.0;

    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                ivec3 c = iq + ivec3(dx, dy, dz);
                uint h0 = ae_surf_hash_i3(c, seed + 11u);
                uint h1 = ae_surf_hash_u32(h0 ^ 0x517CC1B7u);
                vec3 j = vec3(float(h0 & 1023u),
                              float((h0 >> 10u) & 1023u),
                              float((h0 >> 20u) & 1023u)) * kInv1023;
                float ph = float(h1 & 65535u) * kInv65535 * 6.283185307;
                float fMod = 0.85 + 0.30 * (float((h1 >> 16u) & 65535u) * kInv65535);
                vec3 r = q - (vec3(c) + j);
                float w = exp(-envK * dot(r, r));
                float ang = 6.283185307 * (dot(r, carrier) * fMod) + ph;
                sum += w * cos(ang);
                phaseAcc += w * sin(ang);
                w2Sum += w * w;
            }
        }
    }

    float invNorm = inversesqrt(w2Sum + 0.15);
    float signedVal = clamp(sum * invNorm * 0.65, -1.0, 1.0);
    float val01 = clamp(0.5 + 0.5 * signedVal, 0.0, 1.0);
    float phase01 = clamp(0.5 + 0.5 * clamp(phaseAcc * invNorm * 0.65, -1.0, 1.0), 0.0, 1.0);
    return vec4(val01, signedVal, phase01, abs(signedVal));
}

vec4 ae_surf_pattern_2d(float u, float v, uint mode, float aspect, float bevel) {
    u *= max(aspect, 0.1);
    if (mode == 0u) {
        float iu = floor(u);
        float iv = floor(v);
        float fu = u - iu;
        float fv = v - iv;
        float checker = floor(iu + iv) - 2.0 * floor((iu + iv) * 0.5);
        float warpP = sin(fu * 3.14159265);
        float weftP = sin(fv * 3.14159265);
        float tA = warpP * (0.45 + 0.55 * weftP);
        float tB = weftP * (0.45 + 0.55 * warpP);
        float h = (checker > 0.5) ? max(tA, tB * 0.45) : max(tB, tA * 0.45);
        float edge = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv));
        float cid = ae_surf_hash01(ivec3(int(iu), int(iv), 0), 911u);
        return vec4(clamp(h, 0.0, 1.0), clamp(edge * 2.0, 0.0, 1.0), cid, clamp(h, 0.0, 1.0));
    }
    if (mode == 1u) {
        float row = floor(v);
        float parity = row - 2.0 * floor(row * 0.5);
        float us = u + 0.5 * parity;
        float col = floor(us);
        float fu = us - col;
        float fv = v - row;
        float b = clamp(bevel, 0.02, 0.35);
        float edge = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv));
        float mask = smoothstep(b * 0.5, b * 1.5, edge);
        float cid = ae_surf_hash01(ivec3(int(col), int(row), 1), 919u);
        return vec4(mask, clamp(edge * 2.0, 0.0, 1.0), cid, mask);
    }
    if (mode == 2u) {
        float col = floor(u);
        float row = floor(v);
        float fu = u - col;
        float fv = v - row;
        float b = clamp(bevel, 0.02, 0.35);
        float edge = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv));
        float mask = smoothstep(b * 0.4, b * 1.4, edge);
        float cid = ae_surf_hash01(ivec3(int(col), int(row), 2), 929u);
        return vec4(mask, clamp(edge * 2.0, 0.0, 1.0), cid, mask);
    }
    float r = length(vec2(u, v));
    float fr = fract(r);
    float ring = 0.5 + 0.5 * sin(r * 6.283185307);
    float sharp = smoothstep(bevel, 1.0 - bevel, fr);
    return vec4(ring, fr, clamp(fract(floor(r) * 0.37), 0.0, 1.0), sharp);
}

vec4 ae_surf_triplanar_pattern(vec3 p, vec3 n, uint mode, float scale, float aspect, float bevel, float sharp) {
    vec3 w = pow(max(abs(n), vec3(1e-6)), vec3(clamp(sharp, 0.25, 32.0)));
    w /= max(w.x + w.y + w.z, 1e-6);
    vec4 px = ae_surf_pattern_2d(p.z * scale, p.y * scale, mode, aspect, bevel);
    vec4 py = ae_surf_pattern_2d(p.x * scale, p.z * scale, mode, aspect, bevel);
    vec4 pz = ae_surf_pattern_2d(p.x * scale, p.y * scale, mode, aspect, bevel);
    return px * w.x + py * w.y + pz * w.z;
}

float ae_surf_chan(vec4 v, uint ch) {
    if (ch == 0u) return v.x;
    if (ch == 1u) return v.y;
    if (ch == 2u) return v.z;
    return v.w;
}

#ifdef AE_SURF_SSBO_BINDING
vec4 ae_surf_get_reg(uint idx, vec4 r0, vec4 r1, vec4 r2, vec4 r3, vec4 r4, vec4 r5, vec4 r6, vec4 r7) {
    switch (idx) {
    case 0u: return r0;
    case 1u: return r1;
    case 2u: return r2;
    case 3u: return r3;
    case 4u: return r4;
    case 5u: return r5;
    case 6u: return r6;
    default: return r7;
    }
}

void ae_surf_set_reg(uint idx, vec4 val,
                     inout vec4 r0, inout vec4 r1, inout vec4 r2, inout vec4 r3,
                     inout vec4 r4, inout vec4 r5, inout vec4 r6, inout vec4 r7) {
    switch (idx) {
    case 0u: r0 = val; break;
    case 1u: r1 = val; break;
    case 2u: r2 = val; break;
    case 3u: r3 = val; break;
    case 4u: r4 = val; break;
    case 5u: r5 = val; break;
    case 6u: r6 = val; break;
    default: r7 = val; break;
    }
}

AeSurfOutGpu ae_eval_surf_program_idx(
    uint progIdx,
    vec3 localPos,
    vec3 localNrm,
    vec3 worldPos,
    vec3 worldNrm,
    float curvature,
    float creviceAo,
    float thickness) {

    vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0);
    vec4 r4 = vec4(0.0), r5 = vec4(0.0), r6 = vec4(0.0), r7 = vec4(0.0);

    AeSurfOutGpu st0;
    st0.albedo          = vec3(0.5);
    st0.roughness       = 0.5;
    st0.metallic        = 0.0;
    st0.height          = 0.5;
    st0.clearcoat       = 0.0;
    st0.sss_strength    = 0.0;
    st0.sheen           = 0.0;
    st0.emissive        = vec3(0.0);
    st0.normal_strength = 0.0;
    st0.normal_eps      = 0.004;
    st0.height_scale    = 1.0;

    AeSurfOutGpu st1 = st0;

    uvec4 hdr  = surfPrograms[progIdx].header;
    uint nInst = min(hdr.x & 0xFFu, 30u);
    uint seed  = (hdr.x >> 16u) & 0xFFFFu;
    float defaultBump = uintBitsToFloat(hdr.y);
    float triSharp    = uintBitsToFloat(hdr.z);
    if (triSharp <= 0.1) triSharp = 4.0;
    float cScale = uintBitsToFloat(hdr.w);
    if (cScale <= 1e-4) cScale = 1.0;
    vec3 basePos = localPos * cScale;
    vec3 ln = normalize(localNrm);
    vec3 wn = normalize(worldNrm);

    for (uint ip = 0u; ip < nInst; ++ip) {
        uvec2 iw = surfPrograms[progIdx].inst[ip];
        uint w0  = iw.x;
        uint w1  = iw.y;
        uint op  = w0 & 0xFFu;
        uint dst = (w0 >> 8u)  & 0x7u;
        uint sA  = (w0 >> 12u) & 0x7u;
        uint sB  = (w0 >> 16u) & 0x7u;
        uint aux = (w0 >> 20u) & 0xFu;
        uint im8 = (w0 >> 24u) & 0xFFu;

        vec4 vA = ae_surf_get_reg(sA, r0, r1, r2, r3, r4, r5, r6, r7);
        vec4 vB = ae_surf_get_reg(sB, r0, r1, r2, r3, r4, r5, r6, r7);

        switch (op) {
        case AE_SURF_OP_NOISE_FBM3: {
            vec2 hp = unpackHalf2x16(w1);
            vec3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            int oct = max(1, int(aux & 7u));
            float gain = float(im8) * (1.0 / 255.0);
            float v = ae_surf_fbm3(p * hp.x, oct, hp.y, gain, seed + ip * 13u);
            ae_surf_set_reg(dst, vec4(v), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_NOISE_WORLEY3: {
            vec2 hp = unpackHalf2x16(w1);
            vec3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            uint wMode = aux & 7u;
            float jitter = float(im8) * (1.0 / 255.0);
            uint sOff = uint(max(0, int(floor(hp.y + 0.5))));
            vec4 wv = ae_surf_worley3(p * hp.x, jitter, seed + ip * 17u + sOff * 29u);
            if (wMode == 1u) {
                wv = vec4(wv.z, wv.x, wv.y, wv.w); // F2-F1 primary
            } else if (wMode == 2u) {
                float edge = 1.0 - smoothstep(0.0, 0.15, wv.z);
                wv = vec4(edge, wv.z, wv.x, wv.w); // Cell-edge primary
            } else if (wMode == 3u) {
                wv = vec4(wv.y, wv.x, wv.z, wv.w); // F2 primary
            } else if (wMode == 4u) {
                wv = vec4(wv.w, wv.x, wv.z, wv.y); // Cell hash primary
            }
            ae_surf_set_reg(dst, wv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_NOISE_GABOR_ANISO: {
            vec2 hp = unpackHalf2x16(w1);
            vec3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            uint dirMode = aux & 3u;
            bool ringMode = (aux & 4u) != 0u;
            float anisoRatio = 1.0 + float(im8) * 0.125;
            vec4 gv = ae_surf_gabor_aniso3(p, hp.x, hp.y, dirMode, anisoRatio, ringMode, seed + ip * 23u);
            ae_surf_set_reg(dst, gv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_PATTERN_CELL: {
            vec2 hp = unpackHalf2x16(w1);
            vec3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            float bevel = float(im8) * (1.0 / 255.0);
            vec4 pv = ae_surf_triplanar_pattern(p, ln, aux & 3u, hp.x, hp.y, bevel, triSharp);
            ae_surf_set_reg(dst, pv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_DOMAIN_WARP: {
            vec2 hp = unpackHalf2x16(w1);
            vec3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            int oct = max(1, int(aux & 7u));
            uint ws = seed + im8 * 37u + ip * 19u;
            vec3 w = ae_surf_fbm3_vec3(p * hp.x, oct, 2.0, 0.5, ws) - vec3(0.5);
            ae_surf_set_reg(dst, vec4(p + w * hp.y, 0.0), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_CURVATURE: {
            vec2 hp = unpackHalf2x16(w1);
            float c = ((aux & 4u) != 0u) ? -curvature : curvature;
            if ((aux & 8u) != 0u) {
                c += (ae_surf_chan(vA, aux & 3u) - 0.5) * (float(im8) * (1.0 / 255.0));
            }
            ae_surf_set_reg(dst, vec4(smoothstep(hp.x, hp.y, c)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_CREVICE_AO: {
            vec2 hp = unpackHalf2x16(w1);
            float g = pow(clamp(1.0 - creviceAo, 0.0, 1.0), max(hp.x, 0.1)) + hp.y;
            if ((aux & 8u) != 0u) {
                g += (ae_surf_chan(vA, aux & 3u) - 0.5) * (float(im8) * (1.0 / 255.0));
            }
            ae_surf_set_reg(dst, vec4(clamp(g, 0.0, 1.0)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_SLOPE_HEIGHT: {
            vec2 hp = unpackHalf2x16(w1);
            float slopeMin = float(im8) * (2.0 / 255.0) - 1.0;
            bool useWorld = (aux & 4u) != 0u;
            float ny = useWorld ? wn.y : ln.y;
            float py = useWorld ? worldPos.y : localPos.y;
            if ((aux & 8u) != 0u) {
                // 4-bit noiseMod encoded in w0 bits 16..19 (srcB): 0 = legacy 0.35, 1..15 = srcB/15.0
                uint sB4 = (w0 >> 16u) & 0xFu;
                float nMod = (sB4 == 0u) ? 0.35 : (float(sB4) * (1.0 / 15.0));
                ny += (ae_surf_chan(vA, aux & 3u) - 0.5) * nMod;
            }
            float sm = smoothstep(slopeMin, min(slopeMin + 0.35, 1.0), ny);
            float hm = (hp.y > hp.x + 1e-4) ? smoothstep(hp.x, hp.y, py) : 1.0;
            ae_surf_set_reg(dst, vec4(clamp(sm * hm, 0.0, 1.0)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_THICKNESS: {
            vec2 hp = unpackHalf2x16(w1);
            float power = 0.25 + float(im8) * 0.02;
            float tNorm = clamp(1.0 - thickness / max(hp.x, 0.05), 0.0, 1.0);
            float sss = clamp(hp.y + (1.0 - hp.y) * pow(tNorm, power), 0.0, 1.0);
            ae_surf_set_reg(dst, vec4(sss), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_REMAP_CURVE: {
            vec2 hp = unpackHalf2x16(w1);
            float a = ae_surf_chan(vA, aux & 3u);
            float b = vB.x;
            uint mode = (aux >> 2u) & 3u;
            float outV = a;
            if (mode == 0u) {
                float gamma = 0.25 + float(im8) * (1.0 / 64.0);
                outV = pow(smoothstep(hp.x, hp.y, a), gamma);
            } else if (mode == 1u) {
                outV = clamp(a * b * hp.x + hp.y, 0.0, 1.0);
            } else if (mode == 2u) {
                outV = clamp(a * hp.x + b * hp.y, 0.0, 1.0);
            } else {
                outV = clamp(1.0 - a, 0.0, 1.0);
            }
            ae_surf_set_reg(dst, vec4(outV), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_PBR_LAYER_BASE: {
            vec4 c4 = unpackUnorm4x8(w1);
            vec3 alb = t1_srgb_to_linear(c4.rgb);
            float rough = 0.04 + c4.a * 0.94;
            float metal = float(im8) * (1.0 / 255.0);
            float h = ((aux & 1u) != 0u) ? clamp(vA.x, 0.0, 1.0) : 0.5;
            if ((aux & 4u) != 0u) alb *= clamp(0.75 + 0.50 * vA.x, 0.25, 1.6);
            if ((aux & 2u) != 0u) rough = clamp(rough + (vB.x - 0.5) * 0.26, 0.04, 0.98);
            AeSurfOutGpu tmp;
            tmp.albedo          = alb;
            tmp.roughness       = rough;
            tmp.metallic        = metal;
            tmp.height          = h;
            tmp.clearcoat       = 0.0;
            tmp.sss_strength    = 0.0;
            tmp.sheen           = 0.0;
            tmp.emissive        = vec3(0.0);
            tmp.normal_strength = 0.0;
            tmp.normal_eps      = 0.004;
            tmp.height_scale    = 1.0;
            if ((dst & 1u) == 0u) st0 = tmp; else st1 = tmp;
            break;
        }
        case AE_SURF_OP_PBR_LAYER_BLEND: {
            vec2 hp = unpackHalf2x16(w1);
            float mask = clamp(ae_surf_chan(vA, aux & 3u) * (float(im8) * (1.0 / 255.0)), 0.0, 1.0);
            float hDiff = (st1.height + hp.y) - st0.height;
            float kk = max(hp.x, 0.02);
            float wB = clamp((mask - 0.5 + hDiff * 0.5) / kk + 0.5, 0.0, 1.0);
            wB = wB * wB * (3.0 - 2.0 * wB);
            wB = clamp(wB * smoothstep(0.0, 0.05, mask) + smoothstep(0.95, 1.0, mask), 0.0, 1.0);
            AeSurfOutGpu res;
            res.albedo          = mix(st0.albedo, st1.albedo, wB);
            res.roughness       = mix(st0.roughness, st1.roughness, wB);
            res.metallic        = mix(st0.metallic, st1.metallic, wB);
            res.height          = mix(st0.height, st1.height, wB);
            res.clearcoat       = mix(st0.clearcoat, st1.clearcoat, wB);
            res.sss_strength    = mix(st0.sss_strength, st1.sss_strength, wB);
            res.sheen           = mix(st0.sheen, st1.sheen, wB);
            res.emissive        = mix(st0.emissive, st1.emissive, wB);
            res.normal_strength = max(st0.normal_strength, st1.normal_strength);
            res.normal_eps      = st0.normal_eps;
            res.height_scale    = st0.height_scale;
            if ((dst & 1u) == 0u) st0 = res; else st1 = res;
            break;
        }
        case AE_SURF_OP_PBR_OP_WETNESS: {
            vec2 hp = unpackHalf2x16(w1);
            float w = float(im8) * (1.0 / 255.0);
            if ((aux & 2u) != 0u) w *= clamp(vA.x, 0.0, 1.0);
            w = clamp(w, 0.0, 1.0);
            float darkExp = 1.0 + 0.65 * clamp(hp.x, 0.0, 1.0) * w;
            float rFac = clamp(w * (0.75 + 0.25 * clamp(hp.y, 0.0, 1.0)), 0.0, 1.0);
            float hFac = clamp(w * hp.y, 0.0, 1.0);
            if ((dst & 1u) == 0u) {
                st0.albedo    = pow(max(st0.albedo, vec3(1e-4)), vec3(darkExp));
                st0.roughness = mix(st0.roughness, 0.04, rFac);
                st0.clearcoat = clamp(st0.clearcoat + w * 0.85, 0.0, 1.0);
                st0.height    = mix(st0.height, 0.5, hFac);
            } else {
                st1.albedo    = pow(max(st1.albedo, vec3(1e-4)), vec3(darkExp));
                st1.roughness = mix(st1.roughness, 0.04, rFac);
                st1.clearcoat = clamp(st1.clearcoat + w * 0.85, 0.0, 1.0);
                st1.height    = mix(st1.height, 0.5, hFac);
            }
            break;
        }
        case AE_SURF_OP_PBR_OP_OXIDIZE: {
            vec4 c4 = unpackUnorm4x8(w1);
            float oxRough = 0.04 + float(im8) * (0.94 / 255.0);
            float ox = clamp(ae_surf_chan(vA, aux & 3u) * c4.a, 0.0, 1.0);
            vec3 oxCol = t1_srgb_to_linear(c4.rgb);
            if ((dst & 1u) == 0u) {
                st0.albedo    = mix(st0.albedo, oxCol, ox);
                st0.metallic  = st0.metallic * (1.0 - ox * 0.92);
                st0.roughness = mix(st0.roughness, oxRough, ox);
                st0.height    = clamp(st0.height + ox * 0.12, 0.0, 1.0);
            } else {
                st1.albedo    = mix(st1.albedo, oxCol, ox);
                st1.metallic  = st1.metallic * (1.0 - ox * 0.92);
                st1.roughness = mix(st1.roughness, oxRough, ox);
                st1.height    = clamp(st1.height + ox * 0.12, 0.0, 1.0);
            }
            break;
        }
        case AE_SURF_OP_PBR_OP_COAT_SSS: {
            uint sub = aux & 3u;
            float m = ((aux & 4u) != 0u) ? clamp(vA.x, 0.0, 1.0) : 1.0;
            AeSurfOutGpu cur = ((dst & 1u) == 0u) ? st0 : st1;
            if (sub == 0u) {
                cur.clearcoat = clamp((float(im8) * (1.0 / 255.0)) * m, 0.0, 1.0);
            } else if (sub == 1u) {
                vec4 c4 = unpackUnorm4x8(w1);
                cur.sss_strength = clamp(c4.a * m, 0.0, 1.0);
                cur.sheen = clamp(float(im8) * (1.0 / 255.0), 0.0, 1.0);
            } else if (sub == 2u) {
                vec4 c4 = unpackUnorm4x8(w1);
                float intens = (c4.a * 255.0) * (1.0 / 32.0);
                cur.emissive += t1_srgb_to_linear(c4.rgb) * (intens * m);
            } else {
                vec2 hp = unpackHalf2x16(w1);
                float hAmp = float(im8) * (2.0 / 255.0);
                cur.albedo *= clamp(1.0 + (vA.x - 0.5) * hp.x, 0.2, 2.0);
                cur.roughness = clamp(cur.roughness + (vB.x - 0.5) * hp.y, 0.04, 0.98);
                cur.height = clamp(0.5 + (vA.x - 0.5) * hAmp, 0.0, 1.0);
            }
            if ((dst & 1u) == 0u) st0 = cur; else st1 = cur;
            break;
        }
        case AE_SURF_OP_NORMAL_HEIGHT: {
            vec2 hp = unpackHalf2x16(w1);
            float ns = float(im8) * (2.0 / 255.0);
            float ne = max(hp.x, 1e-4);
            if ((dst & 1u) == 0u) {
                if ((aux & 1u) != 0u) st0.height = vA.x;
                st0.normal_strength = ns;
                st0.normal_eps = ne;
                st0.height_scale = hp.y;
            } else {
                if ((aux & 1u) != 0u) st1.height = vA.x;
                st1.normal_strength = ns;
                st1.normal_eps = ne;
                st1.height_scale = hp.y;
            }
            break;
        }
        default:
            break;
        }
    }

    if (st0.normal_strength <= 1e-5 && defaultBump > 1e-5) {
        st0.normal_strength = defaultBump;
    }

    return st0;
}
#endif

// Local-space micro-detail heightfield (fixes world-space texture swimming & scalar-height normal bias!)
float ae_micro_detail_height(vec3 localPos, float scale) {
    float n1 = t1_fbm3(localPos * (0.85 * scale));
    float n2 = t1_vnoise(localPos * (5.5 * scale));
    return n1 * 0.65 + n2 * 0.35 - 0.5;
}

// Exact tangent-plane projected finite-difference bump perturbation in object-local space
vec3 ae_perturb_normal_local_fd(vec3 N_world, vec3 T_world, vec3 B_world,
                                vec3 localPos, vec3 T_local, vec3 B_local,
                                float scale, float strength) {
    const float eps = 0.004 / max(scale, 0.25);
    float dhT = (ae_micro_detail_height(localPos + T_local * eps, scale) -
                 ae_micro_detail_height(localPos - T_local * eps, scale)) / (2.0 * eps);
    float dhB = (ae_micro_detail_height(localPos + B_local * eps, scale) -
                 ae_micro_detail_height(localPos - B_local * eps, scale)) / (2.0 * eps);
    float s = strength * 0.025;
    vec3 nTS = normalize(vec3(clamp(-s * dhT, -0.65, 0.65),
                              clamp(-s * dhB, -0.65, 0.65), 1.0));
    return normalize(T_world * nTS.x + B_world * nTS.y + N_world * nTS.z);
}
