// engine/modules/gfx/src/t1_metal_surf_eval.inc
// Native MSL 16-Opcode 256-Byte ae::surf Real-Time Procedural Surface Evaluator (1:1 parity with t1_surf_eval.glsl)
static const char* const kMetalT1SurfEvalSource = R"MSL(
constant uint AE_SURF_OP_NOP               = 0u;
constant uint AE_SURF_OP_NOISE_FBM3        = 1u;
constant uint AE_SURF_OP_NOISE_WORLEY3     = 2u;
constant uint AE_SURF_OP_NOISE_GABOR_ANISO = 3u;
constant uint AE_SURF_OP_PATTERN_CELL      = 4u;
constant uint AE_SURF_OP_DOMAIN_WARP       = 5u;
constant uint AE_SURF_OP_MASK_CURVATURE    = 6u;
constant uint AE_SURF_OP_MASK_CREVICE_AO   = 7u;
constant uint AE_SURF_OP_MASK_SLOPE_HEIGHT = 8u;
constant uint AE_SURF_OP_MASK_THICKNESS    = 9u;
constant uint AE_SURF_OP_REMAP_CURVE       = 10u;
constant uint AE_SURF_OP_PBR_LAYER_BASE    = 11u;
constant uint AE_SURF_OP_PBR_LAYER_BLEND   = 12u;
constant uint AE_SURF_OP_PBR_OP_WETNESS    = 13u;
constant uint AE_SURF_OP_PBR_OP_OXIDIZE    = 14u;
constant uint AE_SURF_OP_PBR_OP_COAT_SSS   = 15u;
constant uint AE_SURF_OP_NORMAL_HEIGHT     = 16u;

struct AeSurfProgram256Gpu {
    uint4 header;    // x=(instCount | flags<<8 | seed<<16), y=bumpDefault, z=triSharp, w=coordScale
    uint2 inst[30];  // 30 x 8B = 240B -> total 256B exact
};
static_assert(sizeof(AeSurfProgram256Gpu) == 256, "AeSurfProgram256Gpu size");

struct AeSurfOutGpu {
    float3 albedo;
    float  roughness;
    float  metallic;
    float  height;
    float  clearcoat;
    float  sss_strength;
    float  sheen;
    float3 emissive;
    float  normal_strength;
    float  normal_eps;
    float  height_scale;
};

static inline float2 ae_surf_unpack_half2x16(uint w) {
    half2 h = as_type<half2>(w);
    return float2(float(h.x), float(h.y));
}

static inline float4 ae_surf_unpack_unorm4x8(uint w) {
    return float4(
        float((w >>  0u) & 0xFFu) * (1.0f / 255.0f),
        float((w >>  8u) & 0xFFu) * (1.0f / 255.0f),
        float((w >> 16u) & 0xFFu) * (1.0f / 255.0f),
        float((w >> 24u) & 0xFFu) * (1.0f / 255.0f));
}

static inline uint ae_surf_hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

static inline uint ae_surf_hash_i3(int3 c, uint seed) {
    uint h = uint(c.x) * 374761393u +
             uint(c.y) * 668265263u +
             uint(c.z) * 2147483647u +
             seed * 1597334677u;
    return ae_surf_hash_u32(h);
}

static inline float ae_surf_hash01(int3 c, uint seed) {
    return float(ae_surf_hash_i3(c, seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float ae_surf_vnoise3(float3 p, uint seed) {
    float3 fl = floor(p);
    int3 i = int3(fl);
    float3 f = p - fl;
    float3 u = f * f * (3.0f - 2.0f * f);

    float n000 = ae_surf_hash01(i + int3(0, 0, 0), seed);
    float n100 = ae_surf_hash01(i + int3(1, 0, 0), seed);
    float n010 = ae_surf_hash01(i + int3(0, 1, 0), seed);
    float n110 = ae_surf_hash01(i + int3(1, 1, 0), seed);
    float n001 = ae_surf_hash01(i + int3(0, 0, 1), seed);
    float n101 = ae_surf_hash01(i + int3(1, 0, 1), seed);
    float n011 = ae_surf_hash01(i + int3(0, 1, 1), seed);
    float n111 = ae_surf_hash01(i + int3(1, 1, 1), seed);

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z);
}

static inline float ae_surf_fbm3(float3 p, int octaves, float lac, float gain, uint seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int oct = clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum += amp * ae_surf_vnoise3(p, seed + uint(i) * 31u);
        norm += amp;
        p = p * lac + float3(11.3f, 7.1f, 17.7f);
        amp *= gain;
    }
    return (norm > 1e-6f) ? (sum / norm) : 0.5f;
}

static inline float3 ae_surf_hash_vec3(int3 c, uint seed) {
    uint h = ae_surf_hash_i3(c, seed);
    return float3(float(h & 1023u),
                  float((h >> 10u) & 1023u),
                  float((h >> 20u) & 1023u)) * (1.0f / 1023.0f);
}

static inline float3 ae_surf_vnoise3_vec3(float3 p, uint seed) {
    float3 fl = floor(p);
    int3 i = int3(fl);
    float3 f = p - fl;
    float3 u = f * f * (3.0f - 2.0f * f);

    float3 n000 = ae_surf_hash_vec3(i + int3(0, 0, 0), seed);
    float3 n100 = ae_surf_hash_vec3(i + int3(1, 0, 0), seed);
    float3 n010 = ae_surf_hash_vec3(i + int3(0, 1, 0), seed);
    float3 n110 = ae_surf_hash_vec3(i + int3(1, 1, 0), seed);
    float3 n001 = ae_surf_hash_vec3(i + int3(0, 0, 1), seed);
    float3 n101 = ae_surf_hash_vec3(i + int3(1, 0, 1), seed);
    float3 n011 = ae_surf_hash_vec3(i + int3(0, 1, 1), seed);
    float3 n111 = ae_surf_hash_vec3(i + int3(1, 1, 1), seed);

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z);
}

static inline float3 ae_surf_fbm3_vec3(float3 p, int octaves, float lac, float gain, uint seed) {
    float3 sum = float3(0.0f);
    float amp = 0.5f;
    float norm = 0.0f;
    int oct = clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum += amp * ae_surf_vnoise3_vec3(p, seed + uint(i) * 31u);
        norm += amp;
        p = p * lac + float3(11.3f, 7.1f, 17.7f);
        amp *= gain;
    }
    return (norm > 1e-6f) ? (sum / norm) : float3(0.5f);
}

static inline float4 ae_surf_worley3(float3 p, float jitter, uint seed) {
    int3 ip = int3(floor(p));
    float d1 = 1e6f;
    float d2 = 1e6f;
    uint bestH = 0u;
    const float kInv1023 = 1.0f / 1023.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int3 c = ip + int3(dx, dy, dz);
                uint h = ae_surf_hash_i3(c, seed + 1u);
                float3 j = 0.5f + (float3(float(h & 1023u),
                                          float((h >> 10u) & 1023u),
                                          float((h >> 20u) & 1023u)) * kInv1023 - 0.5f) * jitter;
                float3 r = float3(c) + j - p;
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
    float f1 = clamp(sqrt(d1), 0.0f, 1.0f);
    float f2 = clamp(sqrt(d2), 0.0f, 1.0f);
    float cellHash = float(ae_surf_hash_u32(bestH ^ 0x9E3779B9u) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return float4(f1, f2, clamp(f2 - f1, 0.0f, 1.0f), cellHash);
}

static inline float4 ae_surf_gabor_aniso3(float3 p, float freq, float bandwidth, uint dirMode,
                                          float anisoRatio, bool ringMode, uint seed) {
    float invAniso = 1.0f / max(anisoRatio, 1.0f);
    float3 q;
    float3 carrier;
    if (ringMode) {
        float rad = length(p.xz);
        q = float3(rad * freq, p.y * (freq * invAniso), (p.x - p.z) * (freq * 0.35f));
        carrier = float3(1.0f, 0.0f, 0.0f);
    } else if (dirMode == 0u) {
        q = float3(p.x * (freq * invAniso), p.y * freq, p.z * freq);
        carrier = float3(0.0f, 0.70710678f, 0.70710678f);
    } else if (dirMode == 1u) {
        q = float3(p.x * freq, p.y * (freq * invAniso), p.z * freq);
        carrier = float3(0.70710678f, 0.0f, 0.70710678f);
    } else if (dirMode == 2u) {
        q = float3(p.x * freq, p.y * freq, p.z * (freq * invAniso));
        carrier = float3(0.70710678f, 0.70710678f, 0.0f);
    } else {
        float u = (p.x + p.y) * 0.70710678f;
        float v = (p.x - p.y) * 0.70710678f;
        q = float3(u * (freq * invAniso), v * freq, p.z * freq);
        carrier = float3(0.0f, 0.85f, 0.52678f);
    }

    int3 iq = int3(floor(q));
    float envK = 3.14159265f * clamp(bandwidth, 0.25f, 2.5f);
    float sum = 0.0f;
    float w2Sum = 0.0f;
    float phaseAcc = 0.0f;
    const float kInv1023  = 1.0f / 1023.0f;
    const float kInv65535 = 1.0f / 65535.0f;

    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                int3 c = iq + int3(dx, dy, dz);
                uint h0 = ae_surf_hash_i3(c, seed + 11u);
                uint h1 = ae_surf_hash_u32(h0 ^ 0x517CC1B7u);
                float3 j = float3(float(h0 & 1023u),
                                  float((h0 >> 10u) & 1023u),
                                  float((h0 >> 20u) & 1023u)) * kInv1023;
                float ph = float(h1 & 65535u) * kInv65535 * 6.283185307f;
                float fMod = 0.85f + 0.30f * (float((h1 >> 16u) & 65535u) * kInv65535);
                float3 r = q - (float3(c) + j);
                float w = exp(-envK * dot(r, r));
                float ang = 6.283185307f * (dot(r, carrier) * fMod) + ph;
                sum += w * cos(ang);
                phaseAcc += w * sin(ang);
                w2Sum += w * w;
            }
        }
    }

    float invNorm = rsqrt(w2Sum + 0.15f);
    float signedVal = clamp(sum * invNorm * 0.65f, -1.0f, 1.0f);
    float val01 = clamp(0.5f + 0.5f * signedVal, 0.0f, 1.0f);
    float phase01 = clamp(0.5f + 0.5f * clamp(phaseAcc * invNorm * 0.65f, -1.0f, 1.0f), 0.0f, 1.0f);
    return float4(val01, signedVal, phase01, abs(signedVal));
}

static inline float4 ae_surf_pattern_2d(float u, float v, uint mode, float aspect, float bevel) {
    u *= max(aspect, 0.1f);
    if (mode == 0u) {
        float iu = floor(u);
        float iv = floor(v);
        float fu = u - iu;
        float fv = v - iv;
        float checker = floor(iu + iv) - 2.0f * floor((iu + iv) * 0.5f);
        float warpP = sin(fu * 3.14159265f);
        float weftP = sin(fv * 3.14159265f);
        float tA = warpP * (0.45f + 0.55f * weftP);
        float tB = weftP * (0.45f + 0.55f * warpP);
        float h = (checker > 0.5f) ? max(tA, tB * 0.45f) : max(tB, tA * 0.45f);
        float edge = min(min(fu, 1.0f - fu), min(fv, 1.0f - fv));
        float cid = ae_surf_hash01(int3(int(iu), int(iv), 0), 911u);
        return float4(clamp(h, 0.0f, 1.0f), clamp(edge * 2.0f, 0.0f, 1.0f), cid, clamp(h, 0.0f, 1.0f));
    }
    if (mode == 1u) {
        float row = floor(v);
        float parity = row - 2.0f * floor(row * 0.5f);
        float us = u + 0.5f * parity;
        float col = floor(us);
        float fu = us - col;
        float fv = v - row;
        float b = clamp(bevel, 0.02f, 0.35f);
        float edge = min(min(fu, 1.0f - fu), min(fv, 1.0f - fv));
        float mask = smoothstep(b * 0.5f, b * 1.5f, edge);
        float cid = ae_surf_hash01(int3(int(col), int(row), 1), 919u);
        return float4(mask, clamp(edge * 2.0f, 0.0f, 1.0f), cid, mask);
    }
    if (mode == 2u) {
        float col = floor(u);
        float row = floor(v);
        float fu = u - col;
        float fv = v - row;
        float b = clamp(bevel, 0.02f, 0.35f);
        float edge = min(min(fu, 1.0f - fu), min(fv, 1.0f - fv));
        float mask = smoothstep(b * 0.4f, b * 1.4f, edge);
        float cid = ae_surf_hash01(int3(int(col), int(row), 2), 929u);
        return float4(mask, clamp(edge * 2.0f, 0.0f, 1.0f), cid, mask);
    }
    float r = length(float2(u, v));
    float fr = fract(r);
    float ring = 0.5f + 0.5f * sin(r * 6.283185307f);
    float sharp = smoothstep(bevel, 1.0f - bevel, fr);
    return float4(ring, fr, clamp(fract(floor(r) * 0.37f), 0.0f, 1.0f), sharp);
}

static inline float4 ae_surf_triplanar_pattern(float3 p, float3 n, uint mode, float scale, float aspect, float bevel, float sharp) {
    float3 w = pow(max(abs(n), float3(1e-6f)), float3(clamp(sharp, 0.25f, 32.0f)));
    w /= max(w.x + w.y + w.z, 1e-6f);
    float4 px = ae_surf_pattern_2d(p.z * scale, p.y * scale, mode, aspect, bevel);
    float4 py = ae_surf_pattern_2d(p.x * scale, p.z * scale, mode, aspect, bevel);
    float4 pz = ae_surf_pattern_2d(p.x * scale, p.y * scale, mode, aspect, bevel);
    return px * w.x + py * w.y + pz * w.z;
}

static inline float ae_surf_chan(float4 v, uint ch) {
    if (ch == 0u) return v.x;
    if (ch == 1u) return v.y;
    if (ch == 2u) return v.z;
    return v.w;
}

static inline float4 ae_surf_get_reg(uint idx, float4 r0, float4 r1, float4 r2, float4 r3,
                                     float4 r4, float4 r5, float4 r6, float4 r7) {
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

static inline void ae_surf_set_reg(uint idx, float4 val,
                                   thread float4& r0, thread float4& r1, thread float4& r2, thread float4& r3,
                                   thread float4& r4, thread float4& r5, thread float4& r6, thread float4& r7) {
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

static inline AeSurfOutGpu ae_eval_surf_program_idx(
    device const AeSurfProgram256Gpu* surfPrograms,
    uint progIdx,
    float3 localPos,
    float3 localNrm,
    float3 worldPos,
    float3 worldNrm,
    float curvature,
    float creviceAo,
    float thickness
) {
    float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
    float4 r4 = float4(0.0f), r5 = float4(0.0f), r6 = float4(0.0f), r7 = float4(0.0f);

    AeSurfOutGpu st0;
    st0.albedo          = float3(0.5f);
    st0.roughness       = 0.5f;
    st0.metallic        = 0.0f;
    st0.height          = 0.5f;
    st0.clearcoat       = 0.0f;
    st0.sss_strength    = 0.0f;
    st0.sheen           = 0.0f;
    st0.emissive        = float3(0.0f);
    st0.normal_strength = 0.0f;
    st0.normal_eps      = 0.004f;
    st0.height_scale    = 1.0f;

    AeSurfOutGpu st1 = st0;

    uint4 hdr  = surfPrograms[progIdx].header;
    uint nInst = min(hdr.x & 0xFFu, 30u);
    uint seed  = (hdr.x >> 16u) & 0xFFFFu;
    float defaultBump = as_type<float>(hdr.y);
    float triSharp    = as_type<float>(hdr.z);
    if (triSharp <= 0.1f) triSharp = 4.0f;
    float cScale = as_type<float>(hdr.w);
    if (cScale <= 1e-4f) cScale = 1.0f;
    float3 basePos = localPos * cScale;
    float3 ln = normalize(localNrm);
    float3 wn = normalize(worldNrm);

    for (uint ip = 0u; ip < nInst; ++ip) {
        uint2 iw = surfPrograms[progIdx].inst[ip];
        uint w0  = iw.x;
        uint w1  = iw.y;
        uint op  = w0 & 0xFFu;
        uint dst = (w0 >> 8u)  & 0x7u;
        uint sA  = (w0 >> 12u) & 0x7u;
        uint sB  = (w0 >> 16u) & 0x7u;
        uint aux = (w0 >> 20u) & 0xFu;
        uint im8 = (w0 >> 24u) & 0xFFu;

        float4 vA = ae_surf_get_reg(sA, r0, r1, r2, r3, r4, r5, r6, r7);
        float4 vB = ae_surf_get_reg(sB, r0, r1, r2, r3, r4, r5, r6, r7);

        switch (op) {
        case AE_SURF_OP_NOISE_FBM3: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            int oct = max(1, int(aux & 7u));
            float gain = float(im8) * (1.0f / 255.0f);
            float v = ae_surf_fbm3(p * hp.x, oct, hp.y, gain, seed + ip * 13u);
            ae_surf_set_reg(dst, float4(v), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_NOISE_WORLEY3: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            uint wMode = aux & 7u;
            float jitter = float(im8) * (1.0f / 255.0f);
            uint sOff = uint(max(0, int(floor(hp.y + 0.5f))));
            float4 wv = ae_surf_worley3(p * hp.x, jitter, seed + ip * 17u + sOff * 29u);
            if (wMode == 1u) {
                wv = float4(wv.z, wv.x, wv.y, wv.w);
            } else if (wMode == 2u) {
                float edge = 1.0f - smoothstep(0.0f, 0.15f, wv.z);
                wv = float4(edge, wv.z, wv.x, wv.w);
            } else if (wMode == 3u) {
                wv = float4(wv.y, wv.x, wv.z, wv.w);
            } else if (wMode == 4u) {
                wv = float4(wv.w, wv.x, wv.z, wv.y);
            }
            ae_surf_set_reg(dst, wv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_NOISE_GABOR_ANISO: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            uint dirMode = aux & 3u;
            bool ringMode = (aux & 4u) != 0u;
            float anisoRatio = 1.0f + float(im8) * 0.125f;
            float4 gv = ae_surf_gabor_aniso3(p, hp.x, hp.y, dirMode, anisoRatio, ringMode, seed + ip * 23u);
            ae_surf_set_reg(dst, gv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_PATTERN_CELL: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            float bevel = float(im8) * (1.0f / 255.0f);
            float4 pv = ae_surf_triplanar_pattern(p, ln, aux & 3u, hp.x, hp.y, bevel, triSharp);
            ae_surf_set_reg(dst, pv, r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_DOMAIN_WARP: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float3 p = ((aux & 8u) != 0u) ? vA.xyz : basePos;
            int oct = max(1, int(aux & 7u));
            uint ws = seed + im8 * 37u + ip * 19u;
            float3 w = ae_surf_fbm3_vec3(p * hp.x, oct, 2.0f, 0.5f, ws) - float3(0.5f);
            ae_surf_set_reg(dst, float4(p + w * hp.y, 0.0f), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_CURVATURE: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float c = ((aux & 4u) != 0u) ? -curvature : curvature;
            if ((aux & 8u) != 0u) {
                c += (ae_surf_chan(vA, aux & 3u) - 0.5f) * (float(im8) * (1.0f / 255.0f));
            }
            ae_surf_set_reg(dst, float4(smoothstep(hp.x, hp.y, c)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_CREVICE_AO: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float g = pow(clamp(1.0f - creviceAo, 0.0f, 1.0f), max(hp.x, 0.1f)) + hp.y;
            if ((aux & 8u) != 0u) {
                g += (ae_surf_chan(vA, aux & 3u) - 0.5f) * (float(im8) * (1.0f / 255.0f));
            }
            ae_surf_set_reg(dst, float4(clamp(g, 0.0f, 1.0f)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_SLOPE_HEIGHT: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float slopeMin = float(im8) * (2.0f / 255.0f) - 1.0f;
            bool useWorld = (aux & 4u) != 0u;
            float ny = useWorld ? wn.y : ln.y;
            float py = useWorld ? worldPos.y : localPos.y;
            if ((aux & 8u) != 0u) {
                uint sB4 = (w0 >> 16u) & 0xFu;
                float nMod = (sB4 == 0u) ? 0.35f : (float(sB4) * (1.0f / 15.0f));
                ny += (ae_surf_chan(vA, aux & 3u) - 0.5f) * nMod;
            }
            float sm = smoothstep(slopeMin, min(slopeMin + 0.35f, 1.0f), ny);
            float hm = (hp.y > hp.x + 1e-4f) ? smoothstep(hp.x, hp.y, py) : 1.0f;
            ae_surf_set_reg(dst, float4(clamp(sm * hm, 0.0f, 1.0f)), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_MASK_THICKNESS: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float power = 0.25f + float(im8) * 0.02f;
            float tNorm = clamp(1.0f - thickness / max(hp.x, 0.05f), 0.0f, 1.0f);
            float sss = clamp(hp.y + (1.0f - hp.y) * pow(tNorm, power), 0.0f, 1.0f);
            ae_surf_set_reg(dst, float4(sss), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_REMAP_CURVE: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float a = ae_surf_chan(vA, aux & 3u);
            float b = vB.x;
            uint mode = (aux >> 2u) & 3u;
            float outV = a;
            if (mode == 0u) {
                float gamma = 0.25f + float(im8) * (1.0f / 64.0f);
                outV = pow(smoothstep(hp.x, hp.y, a), gamma);
            } else if (mode == 1u) {
                outV = clamp(a * b * hp.x + hp.y, 0.0f, 1.0f);
            } else if (mode == 2u) {
                outV = clamp(a * hp.x + b * hp.y, 0.0f, 1.0f);
            } else {
                outV = clamp(1.0f - a, 0.0f, 1.0f);
            }
            ae_surf_set_reg(dst, float4(outV), r0, r1, r2, r3, r4, r5, r6, r7);
            break;
        }
        case AE_SURF_OP_PBR_LAYER_BASE: {
            float4 c4 = ae_surf_unpack_unorm4x8(w1);
            float3 alb = t1_srgb_to_linear(c4.rgb);
            float rough = 0.04f + c4.a * 0.94f;
            float metal = float(im8) * (1.0f / 255.0f);
            float h = ((aux & 1u) != 0u) ? clamp(vA.x, 0.0f, 1.0f) : 0.5f;
            if ((aux & 4u) != 0u) alb *= clamp(0.75f + 0.50f * vA.x, 0.25f, 1.6f);
            if ((aux & 2u) != 0u) rough = clamp(rough + (vB.x - 0.5f) * 0.26f, 0.04f, 0.98f);
            AeSurfOutGpu tmp;
            tmp.albedo          = alb;
            tmp.roughness       = rough;
            tmp.metallic        = metal;
            tmp.height          = h;
            tmp.clearcoat       = 0.0f;
            tmp.sss_strength    = 0.0f;
            tmp.sheen           = 0.0f;
            tmp.emissive        = float3(0.0f);
            tmp.normal_strength = 0.0f;
            tmp.normal_eps      = 0.004f;
            tmp.height_scale    = 1.0f;
            if ((dst & 1u) == 0u) st0 = tmp; else st1 = tmp;
            break;
        }
        case AE_SURF_OP_PBR_LAYER_BLEND: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float mask = clamp(ae_surf_chan(vA, aux & 3u) * (float(im8) * (1.0f / 255.0f)), 0.0f, 1.0f);
            float hDiff = (st1.height + hp.y) - st0.height;
            float kk = max(hp.x, 0.02f);
            float wB = clamp((mask - 0.5f + hDiff * 0.5f) / kk + 0.5f, 0.0f, 1.0f);
            wB = wB * wB * (3.0f - 2.0f * wB);
            wB = clamp(wB * smoothstep(0.0f, 0.05f, mask) + smoothstep(0.95f, 1.0f, mask), 0.0f, 1.0f);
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
            float2 hp = ae_surf_unpack_half2x16(w1);
            float w = float(im8) * (1.0f / 255.0f);
            if ((aux & 2u) != 0u) w *= clamp(vA.x, 0.0f, 1.0f);
            w = clamp(w, 0.0f, 1.0f);
            float darkExp = 1.0f + 0.65f * clamp(hp.x, 0.0f, 1.0f) * w;
            float rFac = clamp(w * (0.75f + 0.25f * clamp(hp.y, 0.0f, 1.0f)), 0.0f, 1.0f);
            float hFac = clamp(w * hp.y, 0.0f, 1.0f);
            if ((dst & 1u) == 0u) {
                st0.albedo    = pow(max(st0.albedo, float3(1e-4f)), float3(darkExp));
                st0.roughness = mix(st0.roughness, 0.04f, rFac);
                st0.clearcoat = clamp(st0.clearcoat + w * 0.85f, 0.0f, 1.0f);
                st0.height    = mix(st0.height, 0.5f, hFac);
            } else {
                st1.albedo    = pow(max(st1.albedo, float3(1e-4f)), float3(darkExp));
                st1.roughness = mix(st1.roughness, 0.04f, rFac);
                st1.clearcoat = clamp(st1.clearcoat + w * 0.85f, 0.0f, 1.0f);
                st1.height    = mix(st1.height, 0.5f, hFac);
            }
            break;
        }
        case AE_SURF_OP_PBR_OP_OXIDIZE: {
            float4 c4 = ae_surf_unpack_unorm4x8(w1);
            float oxRough = 0.04f + float(im8) * (0.94f / 255.0f);
            float ox = clamp(ae_surf_chan(vA, aux & 3u) * c4.a, 0.0f, 1.0f);
            float3 oxCol = t1_srgb_to_linear(c4.rgb);
            if ((dst & 1u) == 0u) {
                st0.albedo    = mix(st0.albedo, oxCol, ox);
                st0.metallic  = st0.metallic * (1.0f - ox * 0.92f);
                st0.roughness = mix(st0.roughness, oxRough, ox);
                st0.height    = clamp(st0.height + ox * 0.12f, 0.0f, 1.0f);
            } else {
                st1.albedo    = mix(st1.albedo, oxCol, ox);
                st1.metallic  = st1.metallic * (1.0f - ox * 0.92f);
                st1.roughness = mix(st1.roughness, oxRough, ox);
                st1.height    = clamp(st1.height + ox * 0.12f, 0.0f, 1.0f);
            }
            break;
        }
        case AE_SURF_OP_PBR_OP_COAT_SSS: {
            uint sub = aux & 3u;
            float m = ((aux & 4u) != 0u) ? clamp(vA.x, 0.0f, 1.0f) : 1.0f;
            AeSurfOutGpu cur = ((dst & 1u) == 0u) ? st0 : st1;
            if (sub == 0u) {
                cur.clearcoat = clamp((float(im8) * (1.0f / 255.0f)) * m, 0.0f, 1.0f);
            } else if (sub == 1u) {
                float4 c4 = ae_surf_unpack_unorm4x8(w1);
                cur.sss_strength = clamp(c4.a * m, 0.0f, 1.0f);
                cur.sheen = clamp(float(im8) * (1.0f / 255.0f), 0.0f, 1.0f);
            } else if (sub == 2u) {
                float4 c4 = ae_surf_unpack_unorm4x8(w1);
                float intens = (c4.a * 255.0f) * (1.0f / 32.0f);
                cur.emissive += t1_srgb_to_linear(c4.rgb) * (intens * m);
            } else {
                float2 hp = ae_surf_unpack_half2x16(w1);
                float hAmp = float(im8) * (2.0f / 255.0f);
                cur.albedo *= clamp(1.0f + (vA.x - 0.5f) * hp.x, 0.2f, 2.0f);
                cur.roughness = clamp(cur.roughness + (vB.x - 0.5f) * hp.y, 0.04f, 0.98f);
                cur.height = clamp(0.5f + (vA.x - 0.5f) * hAmp, 0.0f, 1.0f);
            }
            if ((dst & 1u) == 0u) st0 = cur; else st1 = cur;
            break;
        }
        case AE_SURF_OP_NORMAL_HEIGHT: {
            float2 hp = ae_surf_unpack_half2x16(w1);
            float ns = float(im8) * (2.0f / 255.0f);
            float ne = max(hp.x, 1e-4f);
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

    if (st0.normal_strength <= 1e-5f && defaultBump > 1e-5f) {
        st0.normal_strength = defaultBump;
    }
    return st0;
}

static inline float ae_micro_detail_height(float3 localPos, float scale) {
    float n1 = t1_fbm3(localPos * (0.85f * scale));
    float n2 = t1_vnoise(localPos * (5.5f * scale));
    return n1 * 0.65f + n2 * 0.35f - 0.5f;
}
)MSL";
