#pragma once
// ae/geo/surf_program.hpp — Genre-Neutral 256-Byte Surface Material Bytecode (ae::surf)
// Dual-backend deterministic PBR procedural surface graph:
//   - Fixed 256-byte POD SurfProgram256 (16B header + 30 x 8B bytecode instructions)
//   - Exact binary parity with ae::gfx::AeSurfProgram256 and GLSL shaders/t1_surf_eval.glsl
//   - 16 minimal physical opcodes: FBM3, Worley3, Anisotropic Gabor, Triplanar PatternCell,
//     DomainWarp, Curvature/CreviceAO/SlopeHeight/Thickness masks, Remap, PBR Layer Base,
//     Height-Blend, Physical Wetness, Oxidize, Clearcoat/SSS/Sheen/Emissive, NormalFromHeight
//   - 100% object-local evaluation by default (0.000 texture swimming under rigid transforms)
//   - Exact tangent-plane projected normal perturbation (0 deg analytical planar slope error)
//   - ZERO external texture dependencies, ZERO libm transcendental calls, 0-bit x86_64 == ARM64.

#include "ae/geo/math.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace ae::surf {

inline constexpr uint32_t kSurfMagic           = 0x53555246u; // 'SURF'
inline constexpr uint32_t kSurfMaxInstructions = 30u;
inline constexpr uint32_t kSurfNumRegs         = 8u;

enum class SurfOpcode : uint8_t {
    Nop              = 0,
    NoiseFbm3        = 1,  // dst=reg, srcA=optPos, aux=(octaves[1..4] | usePos<<3), imm8=gain, w1=f16(scale, lacunarity)
    NoiseWorley3     = 2,  // dst=reg, srcA=optPos, aux=(mode[0..4] | usePos<<3), imm8=jitter, w1=f16(scale, seedOff)
                           //   mode: 0=(f1,f2,f2-f1,hash), 1=(f2-f1,f1,f2,hash), 2=(edge,f2-f1,f1,hash), 3=(f2,f1,f2-f1,hash), 4=(hash,f1,f2-f1,f2)
    NoiseGaborAniso  = 3,  // dst=reg(val01,signed,phase,mask), srcA=optPos, aux=(dirMode[0..3] | ring<<2 | usePos<<3), imm8=aniso, w1=f16(freq, bw)
    PatternCell      = 4,  // dst=reg(mask,edge,cellId,height), srcA=optPos, aux=(pattern[0..3] | usePos<<3), imm8=bevel, w1=f16(scale, aspect)
    DomainWarp       = 5,  // dst=posReg, srcA=optPos, aux=(oct[1..3] | usePos<<3), imm8=seedOff, w1=f16(freq, amp)
    MaskCurvature    = 6,  // dst=reg, srcA=optNoise, aux=(ch[0..1] | concave<<2 | useNoise<<3), imm8=noiseMod, w1=f16(lo, hi)
    MaskCreviceAo    = 7,  // dst=reg, srcA=optNoise, aux=(ch[0..1] | useNoise<<3), imm8=noiseMod, w1=f16(contrast, bias)
    MaskSlopeHeight  = 8,  // dst=reg, srcA=optNoise, srcB=noiseMod4(0=legacy 0.35, 1..15=srcB/15.0), aux=(ch[0..1] | worldSpace<<2 | useNoise<<3), imm8=slopeMinSigned, w1=f16(yLo, yHi)
    MaskThickness    = 9,  // dst=reg, srcA=0, aux=0, imm8=power, w1=f16(scatterDist, minFloor)
    RemapCurve       = 10, // dst=reg, srcA=inA, srcB=inB, aux=(chA[0..1] | mode[0..3]<<2), imm8=gammaOrMix, w1=f16(p0, p1)
    PbrLayerBase     = 11, // dst=slot(0/1), srcA=height/albReg, srcB=roughReg, aux=flags(1=h,2=rMod,4=aMod), imm8=metal, w1=rgba8(r,g,b,rough)
    PbrLayerBlend    = 12, // dst=outSlot(0/1), srcA=maskReg, srcB=0, aux=chA, imm8=maskStrength, w1=f16(heightBlendK, heightBiasB)
    PbrOpWetness     = 13, // dst=slot(0/1), srcA=wetMaskReg, aux=(1=uniformOnly,2=maskMul), imm8=wetAmt, w1=f16(porosity, puddleFlatten)
    PbrOpOxidize     = 14, // dst=slot(0/1), srcA=oxMaskReg, aux=chA, imm8=oxRough, w1=rgba8(r,g,b,strength)
    PbrOpCoatSss     = 15, // dst=slot(0/1), srcA=maskReg, srcB=auxReg, aux=(subOp[0..3] | useMask<<2), imm8=param, w1=rgba8 or f16
    NormalFromHeight = 16, // dst=slot(0/1), srcA=optHeightReg, aux=(useReg<<0), imm8=strength, w1=f16(eps, heightScale)
};

struct SurfInst {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
};
static_assert(sizeof(SurfInst) == 8, "SurfInst must be 8 bytes");

// Exact 256-byte POD surface program (16B header + 30 x 8B instructions = 256B).
struct alignas(16) SurfProgram256 {
    uint32_t header0 = 0u; // bits 0..7 = instCount (0..30), bits 8..15 = flags, bits 16..31 = seed16
    uint32_t header1 = 0u; // float bits: default bump strength
    uint32_t header2 = 0u; // float bits: triplanar sharpness
    uint32_t header3 = 0u; // float bits: coord scale
    SurfInst inst[kSurfMaxInstructions]{};

    [[nodiscard]] uint32_t instCount() const noexcept {
        uint32_t c = header0 & 0xFFu;
        return (c <= kSurfMaxInstructions) ? c : kSurfMaxInstructions;
    }
    [[nodiscard]] uint32_t flags() const noexcept { return (header0 >> 8u) & 0xFFu; }
    [[nodiscard]] uint32_t seed() const noexcept { return (header0 >> 16u) & 0xFFFFu; }
    [[nodiscard]] float coordScale() const noexcept {
        float s = std::bit_cast<float>(header3);
        return (s > 1e-4f) ? s : 1.0f;
    }
    [[nodiscard]] float defaultBumpStrength() const noexcept {
        float s = std::bit_cast<float>(header1);
        return (s >= 0.0f) ? s : 0.25f;
    }
    [[nodiscard]] float triplanarSharpness() const noexcept {
        float s = std::bit_cast<float>(header2);
        return (s > 1e-4f) ? s : 4.0f;
    }
};
static_assert(sizeof(SurfProgram256) == 256, "SurfProgram256 must be exactly 256 bytes");
static_assert(alignof(SurfProgram256) == 16, "SurfProgram256 must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<SurfProgram256>);

// Portable IEEE-754 binary16 pack/unpack (bit-exact with GLSL packHalf2x16 / unpackHalf2x16)
[[nodiscard]] inline uint16_t surfFloatToF16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127 + 15;
    if (unbiased >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased <= 0) {
        if (unbiased < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - unbiased);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13u));
    }
    const uint32_t rounded = mant + 0x00001000u;
    if ((rounded & 0x00800000u) != 0u) {
        const uint32_t e2 = static_cast<uint32_t>(unbiased + 1);
        if (e2 >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (e2 << 10u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(unbiased) << 10u) | (rounded >> 13u));
}

[[nodiscard]] inline float surfF16ToFloat(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u));
    }
    if (exp == 31u) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13u));
    }
    return std::bit_cast<float>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

[[nodiscard]] inline uint32_t surfPackHalf2x16(float a, float b) noexcept {
    return static_cast<uint32_t>(surfFloatToF16(a)) |
           (static_cast<uint32_t>(surfFloatToF16(b)) << 16u);
}

inline void surfUnpackHalf2x16(uint32_t packed, float& outA, float& outB) noexcept {
    outA = surfF16ToFloat(static_cast<uint16_t>(packed & 0xFFFFu));
    outB = surfF16ToFloat(static_cast<uint16_t>((packed >> 16u) & 0xFFFFu));
}

[[nodiscard]] inline uint8_t surfFloatToU8(float v) noexcept {
    const float c = ae::geo::clamp01(v) * 255.0f + 0.5f;
    const int iv = static_cast<int>(ae::geo::detFloor(c));
    return static_cast<uint8_t>((iv < 0) ? 0 : (iv > 255 ? 255 : iv));
}

[[nodiscard]] inline uint32_t surfPackRgba8(float r, float g, float b, float a) noexcept {
    return static_cast<uint32_t>(surfFloatToU8(r)) |
           (static_cast<uint32_t>(surfFloatToU8(g)) << 8u) |
           (static_cast<uint32_t>(surfFloatToU8(b)) << 16u) |
           (static_cast<uint32_t>(surfFloatToU8(a)) << 24u);
}

[[nodiscard]] inline uint32_t surfPackW0(SurfOpcode op, uint8_t dst, uint8_t srcA, uint8_t srcB,
                                         uint8_t aux, uint8_t imm8) noexcept {
    return static_cast<uint32_t>(op) |
           ((static_cast<uint32_t>(dst)  & 0xFu) << 8u)  |
           ((static_cast<uint32_t>(srcA) & 0xFu) << 12u) |
           ((static_cast<uint32_t>(srcB) & 0xFu) << 16u) |
           ((static_cast<uint32_t>(aux)  & 0xFu) << 20u) |
           (static_cast<uint32_t>(imm8)          << 24u);
}

// Fluent C++23 SurfProgram256 builder (allocates registers 0..7 and appends up to 30 instructions).
class SurfBuilder {
public:
    explicit SurfBuilder(uint16_t seed = 1337u, float coordScale = 1.0f);

    uint8_t noiseFbm3(uint8_t dstReg, float scale, uint8_t octaves = 3, float lacunarity = 2.03f,
                      float gain = 0.5f, int8_t posReg = -1);
    // mode: 0=F1 (default, backward compatible), 1=F2-F1 (ridge/crack), 2=cell-edge highlight, 3=F2, 4=cellHash
    uint8_t noiseWorley3(uint8_t dstReg, float scale, float jitter = 0.85f, float seedOffset = 0.0f,
                         int8_t posReg = -1, uint8_t mode = 0u);
    // dirMode: 0=+X streaks, 1=+Y streaks, 2=+Z streaks, 3=diagonal; ringMode=true for concentric wood rings
    uint8_t noiseGaborAniso(uint8_t dstReg, float freq, float bandwidth, uint8_t dirMode = 1,
                            float anisoRatio = 12.0f, bool ringMode = false, int8_t posReg = -1);
    // patternMode: 0=woven cloth, 1=ashlar/brick, 2=ceramic/hex tile, 3=concentric rings
    uint8_t patternCell(uint8_t dstReg, uint8_t patternMode, float scale, float aspect = 1.0f,
                        float bevel = 0.12f, int8_t posReg = -1);
    uint8_t domainWarp(uint8_t dstPosReg, float freq, float amp, uint8_t octaves = 2,
                       uint8_t seedOff = 0, int8_t srcPosReg = -1);

    uint8_t maskCurvature(uint8_t dstReg, float lo, float hi, bool concave = false,
                          int8_t noiseReg = -1, float noiseMod = 0.0f);
    uint8_t maskCreviceAo(uint8_t dstReg, float contrast = 1.4f, float bias = 0.0f,
                          int8_t noiseReg = -1, float noiseMod = 0.0f);
    uint8_t maskSlopeHeight(uint8_t dstReg, float slopeMin, float yLo, float yHi,
                            bool worldSpace = false, int8_t noiseReg = -1, float noiseMod = 0.0f);
    uint8_t maskThickness(uint8_t dstReg, float scatterDist = 0.55f, float minFloor = 0.05f, float power = 1.4f);

    uint8_t remapSmoothstep(uint8_t dstReg, uint8_t srcA, uint8_t chA, float lo, float hi, float gamma = 1.0f);
    uint8_t remapMul(uint8_t dstReg, uint8_t srcA, uint8_t chA, uint8_t srcB, float scale = 1.0f, float bias = 0.0f);
    uint8_t remapAdd(uint8_t dstReg, uint8_t srcA, uint8_t chA, uint8_t srcB, float wA = 0.5f, float wB = 0.5f);
    uint8_t remapInvert(uint8_t dstReg, uint8_t srcA, uint8_t chA = 0);

    // Base color given in sRGB [0,1]^3 for high dark-end precision in 8 bits (decoded to linear inside VM)
    void pbrLayerBase(uint8_t slot, const ae::geo::Vec3& albedoSrgb, float roughness, float metallic,
                      int8_t heightAlbReg = -1, int8_t roughReg = -1,
                      bool modHeight = true, bool modRough = false, bool modAlbedo = false);
    void pbrLayerBlend(uint8_t outSlot, uint8_t maskReg, float maskStrength = 1.0f,
                       float heightBlendK = 0.16f, float heightBiasB = 0.0f, uint8_t chMask = 0);
    void pbrOpWetness(uint8_t slot, float wetAmount, float porosity = 0.55f, float puddleFlatten = 0.65f,
                      int8_t wetMaskReg = -1);
    void pbrOpOxidize(uint8_t slot, uint8_t maskReg, const ae::geo::Vec3& oxideSrgb,
                      float oxideRough = 0.86f, float strength = 1.0f, uint8_t chMask = 0);
    void pbrOpClearcoat(uint8_t slot, float clearcoat, float coatRough = 0.06f, int8_t maskReg = -1);
    void pbrOpSssSheen(uint8_t slot, const ae::geo::Vec3& sssSrgb, float sssStrength, float sheen = 0.0f,
                       int8_t maskReg = -1);
    void pbrOpEmissive(uint8_t slot, const ae::geo::Vec3& emissiveSrgb, float intensity, int8_t maskReg = -1);
    void pbrOpModulate(uint8_t slot, uint8_t srcAlbHeightReg, uint8_t srcRoughReg,
                       float albedoAmp, float roughAmp, float heightAmp);
    void normalFromHeight(uint8_t slot, float strength, float eps = 0.004f, float heightScale = 1.0f,
                          int8_t heightRegOverride = -1);

    void setDefaultBumpStrength(float strength) noexcept;
    void setTriplanarSharpness(float sharpness) noexcept;

    [[nodiscard]] SurfProgram256 compile() const noexcept;
    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] bool overflowed() const noexcept { return overflowed_; }
    [[nodiscard]] bool hasError() const noexcept { return overflowed_; }
    [[nodiscard]] bool ok() const noexcept { return !overflowed_; }
    [[nodiscard]] uint32_t droppedCount() const noexcept { return droppedCount_; }

private:
    void emit(uint32_t w0, uint32_t w1);
    SurfProgram256 prog_{};
    uint32_t count_ = 0u;
    uint32_t droppedCount_ = 0u;
    bool overflowed_ = false;
};

// Evaluation input (object-local coordinates by default -> 0.000 swimming under rigid rotation!)
struct SurfEvalInput {
    ae::geo::Vec3 localPos{0.0f, 0.0f, 0.0f};
    ae::geo::Vec3 localNormal{0.0f, 1.0f, 0.0f};
    ae::geo::Vec4 localTangent{1.0f, 0.0f, 0.0f, 1.0f}; // xyz=tangent, w=handedness (+1/-1)
    ae::geo::Vec3 worldPos{0.0f, 0.0f, 0.0f};
    ae::geo::Vec3 worldNormal{0.0f, 1.0f, 0.0f};
    float         curvature = 0.0f;  // C18 signed mean curvature in [-1, 1]
    float         creviceAo = 1.0f;  // C18 SDF crevice AO in [0, 1]
    float         thickness = 0.5f;  // C18 inward thickness in [0, 1]
};

struct SurfEvalOutput {
    ae::geo::Vec3 albedoLinear{0.5f, 0.5f, 0.5f};
    ae::geo::Vec3 normalTS{0.0f, 0.0f, 1.0f};     // Exact tangent-space perturbed normal
    ae::geo::Vec3 normalLocal{0.0f, 1.0f, 0.0f};  // Perturbed normal in object-local space
    float         roughness      = 0.5f;
    float         metallic       = 0.0f;
    float         ao             = 1.0f;
    float         height         = 0.5f;
    float         clearcoat      = 0.0f;
    float         clearcoatRough = 0.06f;
    float         sssStrength    = 0.0f;
    ae::geo::Vec3 sssColor{0.0f, 0.0f, 0.0f};
    float         sheen          = 0.0f;
    ae::geo::Vec3 emissiveLinear{0.0f, 0.0f, 0.0f};
};

// Pure deterministic CPU evaluator for SurfProgram256 (0 libm calls, 0-bit x86_64 == ARM64).
// Computes exact tangent-frame projected normal perturbation when normalFromHeight strength > 0.
[[nodiscard]] SurfEvalOutput evalSurfProgram(const SurfProgram256& prog, const SurfEvalInput& in,
                                             bool computeNormal = true) noexcept;

// Exact tangent-space normal from arbitrary scalar 3D heightfield projected onto orthonormal (T, B, N):
//   N_ts = normalize(-strength * (grad(h) . T), -strength * (grad(h) . B), 1.0)
// For planar h(u, v) = a*u + b*v along (T, B), returns analytical normalize(-strength*a, -strength*b, 1).
[[nodiscard]] ae::geo::Vec3 computeTangentNormalFromHeightFn(
    const std::function<float(const ae::geo::Vec3&)>& heightFn,
    const ae::geo::Vec3& p,
    const ae::geo::Vec3& T,
    const ae::geo::Vec3& B,
    float strength,
    float eps = 0.002f) noexcept;

// 8 Genre-Neutral Physical Material Presets (0 bytes external textures!)
enum class SurfPreset : uint8_t {
    BrushedAluminum        = 0, // Anisotropic Gabor hairline streaks + subtle roughness variation
    WornPaintedCastIron    = 1, // Curvature edge wear exposing metal + CreviceAO cavity grime + Height-Blend
    NaturalWoodGrain       = 2, // Domain-warped anisotropic Gabor wood fibers + concentric rings
    PorousBasaltConcrete   = 3, // Multi-octave FBM + Worley mineral pores + cavity dirt
    WetAsphaltStone        = 4, // Porous aggregate + Physical Wetness (darkening + rough->0.04 + F0 clearcoat)
    AutomotiveClearcoat    = 5, // Metallic flake basecoat + high-gloss dielectric Clearcoat lobe
    TranslucentJadeOrganic = 6, // Thickness-driven Subsurface Scattering (Thin-Translucency) + veined warp
    WovenTextileCeramic    = 7, // Triplanar woven/ceramic cell pattern + fabric sheen + micro-normal relief
    Count                  = 8
};

[[nodiscard]] const char* surfPresetName(SurfPreset preset) noexcept;
[[nodiscard]] SurfProgram256 makeSurfPreset(SurfPreset preset, uint16_t seed = 1337u) noexcept;

// Legacy matId [0..9] genre-neutral physical mapping for uv_pbr compatibility (0 fantasy identifiers)
[[nodiscard]] SurfProgram256 makeLegacyPhysicalPreset(uint8_t matId, uint16_t seed = 42u) noexcept;

// Baked RGBA8 texture maps for a SurfProgram256 (suitable for Fast BC7 KTX2 encoding & GPU upload)
struct BakedSurfMapsRgba8 {
    uint32_t width  = 0u;
    uint32_t height = 0u;
    std::vector<uint8_t> albedoSrgb;  // RGBA8 (sRGB RGB, A=255)
    std::vector<uint8_t> normalLin;   // RGBA8 (linear tangent-space normal XYZ*0.5+0.5, A=255)
    std::vector<uint8_t> ormLin;      // RGBA8 (R=AO, G=Roughness, B=Metallic, A=Clearcoat)
};

// Deterministically bake a SurfProgram256 over a curved test patch (with varying curvature/AO/thickness)
// into RGBA8 Albedo/Normal/ORM maps (1T == 8T & x86_64 == ARM64 bit-exact!).
[[nodiscard]] BakedSurfMapsRgba8 bakeSurfProgramPatchRgba8(
    const SurfProgram256& prog,
    uint32_t width,
    uint32_t height,
    int numThreads = 8);

} // namespace ae::surf

namespace ae::geo {
namespace surf = ae::surf;
} // namespace ae::geo
