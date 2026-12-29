#pragma once
// ae/gfx/t1_types.hpp — Canonical Reify T1 Non-Mesh-Shader Indexed Raster ABI Types
// Engine-neutral, 100% data-driven (zero hardcoded materials or game vocabulary).
// Exact binary parity with engine/modules/gfx/shaders/t1_common.glsl and future Metal T1 backend.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace ae::gfx {

// =========================================================================
// 0. Quality Tiers (Staged Layering on Identical Scene Table & shade())
// =========================================================================
enum class QualityTier : uint32_t {
    T1 = 1u, // Non-mesh-shader indexed indirect raster + 3-Cascade CSM PCF + SSCS
    T2 = 2u, // Meshlet + 2-Pass Hi-Z Occlusion Culling + R32_UINT VisBuf + 100-actor GPU DQS
    T3 = 3u, // T2 + Half-Res Hardware RQ Shadows + Half-Res 1-Bounce GI (SVGF) + Halton Upscale + Translucent/Water + Froxel Volumetrics
};

// =========================================================================
// 1. Unified 64-byte Vertex Layout (ReifyVertex)
//    Shared byte-for-byte between procedural geometry, 32-bone GPU DQS actors,
//    and external standard glTF 2.0 / GLB imported meshes.
// =========================================================================
struct alignas(16) ReifyVertex {
    float    pos[3]         = {0.0f, 0.0f, 0.0f};
    float    u              = 0.0f;
    float    norm[3]        = {0.0f, 1.0f, 0.0f};
    float    v              = 0.0f;
    float    tangent[4]     = {1.0f, 0.0f, 0.0f, 1.0f}; // xyz = tangent, w = handedness (+1/-1)
    uint32_t material_index = 0u;
    float    rough_scale    = 1.0f;
    float    metal_scale    = 1.0f;
    float    ao             = 1.0f;
};
static_assert(sizeof(ReifyVertex) == 64, "ReifyVertex must be exactly 64 bytes");
static_assert(alignof(ReifyVertex) == 16, "ReifyVertex must be 16-byte aligned");
static_assert(offsetof(ReifyVertex, pos) == 0);
static_assert(offsetof(ReifyVertex, u) == 12);
static_assert(offsetof(ReifyVertex, norm) == 16);
static_assert(offsetof(ReifyVertex, v) == 28);
static_assert(offsetof(ReifyVertex, tangent) == 32);
static_assert(offsetof(ReifyVertex, material_index) == 48);
static_assert(offsetof(ReifyVertex, rough_scale) == 52);
static_assert(offsetof(ReifyVertex, metal_scale) == 56);
static_assert(offsetof(ReifyVertex, ao) == 60);

// =========================================================================
// 2. 32-Bone (up to 64-Bone) GPU DQS Bind-Pose Vertex (4-Bone & 8-Bone),
//    Morph Targets (Blendshapes), & Dual Quaternion
// =========================================================================
inline constexpr uint32_t T1_MAX_SKIN_INFLUENCES = 8u;
inline constexpr uint32_t T1_MAX_MORPH_TARGETS   = 64u;
inline constexpr uint32_t T1_MORPH_ONLY_POSE     = 0xFFFFFFFEu; // Sentinel pose offset for morph-only meshes without bone palette

struct alignas(16) T1SkinBindVertex {
    float    pos_u[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
    float    norm_v[4]      = {0.0f, 1.0f, 0.0f, 0.0f};
    float    tangent[4]     = {1.0f, 0.0f, 0.0f, 1.0f};
    uint32_t joints[4]      = {0u, 0u, 0u, 0u};
    float    weights[4]     = {1.0f, 0.0f, 0.0f, 0.0f};
    uint32_t material_index = 0u;
    float    rough_scale    = 1.0f;
    float    metal_scale    = 1.0f;
    float    ao             = 1.0f;
};
static_assert(sizeof(T1SkinBindVertex) == 96, "T1SkinBindVertex must be 96 bytes");
static_assert(alignof(T1SkinBindVertex) == 16);

struct alignas(16) T1SkinBindVertex8 {
    float    pos_u[4]       = {0.0f, 0.0f, 0.0f, 0.0f};
    float    norm_v[4]      = {0.0f, 1.0f, 0.0f, 0.0f};
    float    tangent[4]     = {1.0f, 0.0f, 0.0f, 1.0f};
    uint32_t joints[4]      = {0u, 0u, 0u, 0u};         // JOINTS_0 (influences 0..3)
    float    weights[4]     = {1.0f, 0.0f, 0.0f, 0.0f}; // WEIGHTS_0 (influences 0..3)
    uint32_t joints_hi[4]   = {0u, 0u, 0u, 0u};         // JOINTS_1 (influences 4..7)
    float    weights_hi[4]  = {0.0f, 0.0f, 0.0f, 0.0f}; // WEIGHTS_1 (influences 4..7)
    uint32_t material_index = 0u;
    float    rough_scale    = 1.0f;
    float    metal_scale    = 1.0f;
    float    ao             = 1.0f;

    [[nodiscard]] static constexpr T1SkinBindVertex8 from_4bone(const T1SkinBindVertex& v) noexcept {
        T1SkinBindVertex8 out{};
        for (int i = 0; i < 4; ++i) {
            out.pos_u[i]      = v.pos_u[i];
            out.norm_v[i]     = v.norm_v[i];
            out.tangent[i]    = v.tangent[i];
            out.joints[i]     = v.joints[i];
            out.weights[i]    = v.weights[i];
            out.joints_hi[i]  = 0u;
            out.weights_hi[i] = 0.0f;
        }
        out.material_index = v.material_index;
        out.rough_scale    = v.rough_scale;
        out.metal_scale    = v.metal_scale;
        out.ao             = v.ao;
        return out;
    }
};
static_assert(sizeof(T1SkinBindVertex8) == 128, "T1SkinBindVertex8 must be 128 bytes");
static_assert(alignof(T1SkinBindVertex8) == 16);

struct alignas(16) T1MorphDelta {
    float delta_pos[4]     = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz = position delta (m), w = 0
    float delta_normal[4]  = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz = normal delta, w = 0
    float delta_tangent[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // xyz = tangent delta, w = 0
};
static_assert(sizeof(T1MorphDelta) == 48, "T1MorphDelta must be 48 bytes");
static_assert(alignof(T1MorphDelta) == 16);

struct T1MorphTargetDesc {
    std::string               name;
    std::vector<T1MorphDelta> deltas;         // Must match mesh vertex_count
    float                     default_weight = 0.0f;
};

struct alignas(16) T1SkinMorphMetaGpu {
    uint32_t morph_delta_offset = 0u;
    uint32_t morph_target_count = 0u;
    uint32_t weight_offset      = 0xFFFFFFFFu;
    uint32_t prev_weight_offset = 0xFFFFFFFFu;
};
static_assert(sizeof(T1SkinMorphMetaGpu) == 16, "T1SkinMorphMetaGpu must be 16 bytes");
static_assert(alignof(T1SkinMorphMetaGpu) == 16);

struct alignas(16) T1DualQuat {
    float real[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // (x, y, z, w)
    float dual[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // (x, y, z, w)
};
static_assert(sizeof(T1DualQuat) == 32, "T1DualQuat must be 32 bytes");
static_assert(alignof(T1DualQuat) == 16);

// =========================================================================
// 3. Data-Driven PBR Material Table Entry (zero hardcoded game materials!)
// =========================================================================
inline constexpr uint32_t T1_INVALID_INDEX             = 0xFFFFFFFFu;
inline constexpr uint32_t T1_MAT_FLAG_DOUBLE_SIDED     = 1u << 0;
inline constexpr uint32_t T1_MAT_FLAG_ALPHA_MASK       = 1u << 1;
inline constexpr uint32_t T1_MAT_FLAG_MICRO_DETAIL     = 1u << 2;
inline constexpr uint32_t T1_MAT_FLAG_TRANSLUCENT      = 1u << 3;
inline constexpr uint32_t T1_MAT_FLAG_WATER            = 1u << 4;
inline constexpr uint32_t T1_MAT_FLAG_SURF_PROGRAM     = 1u << 5; // Execute 256B AeSurfProgram256 bytecode in object-local space
inline constexpr uint32_t T1_MAT_FLAG_GEO_VERTEX_ATTRS = 1u << 6; // Vertex (rough_scale, metal_scale, ao) carry C18 (curvature, thickness, crevice_ao)
inline constexpr uint32_t T1_MAX_BINDLESS_TEXTURES       = 16384u;
inline constexpr uint32_t T1_METAL_MAX_BINDLESS_TEXTURES = T1_MAX_BINDLESS_TEXTURES;
inline constexpr uint32_t T1_MAX_CSM_CASCADES          = 3u;
inline constexpr uint32_t T1_LOCAL_SHADOW_ATLAS_RES    = 4096u; // Adaptive 4x4 (1024px) or 8x8 (512px) D32_FLOAT tiles
inline constexpr uint32_t T1_LOCAL_SHADOW_TILE_RES     = 512u;
inline constexpr uint32_t T1_LOCAL_SHADOW_GRID_DIM     = 8u;
inline constexpr uint32_t T1_LOCAL_SHADOW_MAX_VIEWS    = 64u;
inline constexpr uint32_t T1_LOCAL_SHADOW_MAX_LIGHTS   = 64u;
inline constexpr uint32_t T1_LIGHT_FLAG_NO_SHADOW         = 1u << 0; // Opt-out flag on T1LightGpu::flags (0 = casts shadows)
inline constexpr uint32_t T1_LIGHT_FLAG_AREA_SHAPE_SHIFT  = 1u;      // Bits 1..2 encode T1AreaLightShape
inline constexpr uint32_t T1_LIGHT_FLAG_AREA_SHAPE_MASK   = 3u << 1;
inline constexpr uint32_t T1_MAX_CUSTOM_MATERIAL_SLOTS = 16u;     // Custom material slots 1..16 (0 = built-in PBR)
inline constexpr uint32_t T1_CUSTOM_USER_PARAMS_BYTES  = 256u;    // 16 x float4 user uniform block
inline constexpr uint32_t T1_MAX_LIGHTS                = 2048u;
inline constexpr uint32_t T1_MAX_UI_TEXTURES           = 16u;
inline constexpr uint32_t T1_MAX_GPU_INSTANCES         = 65536u;
inline constexpr uint32_t T1_MAX_GPU_MESHES            = 8192u;
inline constexpr uint32_t T1_CLUSTER_X                 = 16u;
inline constexpr uint32_t T1_CLUSTER_Y                 = 9u;
inline constexpr uint32_t T1_CLUSTER_Z                 = 24u;
inline constexpr uint32_t T1_CLUSTER_COUNT             = T1_CLUSTER_X * T1_CLUSTER_Y * T1_CLUSTER_Z; // 3,456
inline constexpr uint32_t T1_CLUSTER_MAX_LIGHTS        = 128u;
inline constexpr uint32_t T1_UI_TILE_SIZE              = 16u;
inline constexpr uint32_t T1_UI_TILE_MAX_CMDS          = 128u;
inline constexpr uint32_t T2_MAX_MESHLET_VERTS         = 64u;
inline constexpr uint32_t T2_MAX_MESHLET_TRIS          = 124u;
inline constexpr uint32_t T3_FROXEL_W                  = 160u;
inline constexpr uint32_t T3_FROXEL_H                  = 90u;
inline constexpr uint32_t T3_FROXEL_D                  = 64u;

enum class T1BlendMode : uint32_t {
    Opaque      = 0u,
    AlphaMask   = 1u,
    AlphaBlend  = 2u,
    WeightedOit = 3u,
};

enum class T1AreaLightShape : uint32_t {
    Sphere = 0u,
    Disk   = 1u,
    Tube   = 2u,
    Rect   = 3u,
};

enum class T1AaMode : uint32_t {
    None = 0u,
    Fxaa = 1u,
    Taa  = 2u,
};

struct T1LightExtDesc {
    bool             cast_shadows    = true;
    float            shadow_near_m   = 0.0f;  // 0 => default 0.01 m clamped to [0.002, 0.05 * range]
    T1AreaLightShape shape           = T1AreaLightShape::Sphere;
    float            radius_m        = -1.0f; // <0 => inherit AeFrameLightV3::radius
    float            width_m         = 0.0f;  // Tube length or Rect width (meters)
    float            height_m        = 0.0f;  // Rect height (meters)
    float            tangent_axis[3] = {1.0f, 0.0f, 0.0f}; // World-space tangent axis for Tube / Rect
};

struct alignas(16) T1PbrMaterial {
    float       base_color_factor[4] = {1.0f, 1.0f, 1.0f, 1.0f}; // linear rgba
    float       emissive_alpha[4]    = {0.0f, 0.0f, 0.0f, 0.5f}; // linear rgb emissive, a = alpha_cutoff
    float       pbr_factors[4]       = {0.0f, 0.5f, 1.0f, 1.0f}; // x=metallic, y=roughness, z=normal_scale, w=occlusion_strength
    uint32_t    tex_indices[4]       = {T1_INVALID_INDEX, T1_INVALID_INDEX, T1_INVALID_INDEX, T1_INVALID_INDEX}; // albedo, normal, orm, emissive
    uint32_t    flags                = 0u;
    float       detail_scale         = 1.0f;
    float       detail_strength      = 0.0f;
    float       clearcoat            = 0.0f;
    uint32_t    custom_shader_slot   = 0u;                       // 0 = built-in PBR, 1..16 = custom material shader slot
    uint32_t    custom_tex_index     = T1_INVALID_INDEX;         // optional custom 2D texture slot for custom shader
    T1BlendMode blend_mode           = T1BlendMode::Opaque;      // Opaque / AlphaMask / AlphaBlend / WeightedOit
    uint32_t    custom_pad           = 0u;
    float       custom_params[16]    = {};                       // 4 x float4 inline per-material user parameters
};
static_assert(sizeof(T1PbrMaterial) == 160, "T1PbrMaterial must be 160 bytes");
static_assert(alignof(T1PbrMaterial) == 16);
static_assert(offsetof(T1PbrMaterial, tex_indices) == 48);

[[nodiscard]] inline constexpr bool t1_mat_is_alpha_mask(const T1PbrMaterial& m) noexcept {
    return (m.blend_mode == T1BlendMode::AlphaMask) || ((m.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u);
}

[[nodiscard]] inline constexpr bool t1_mat_is_wboit(const T1PbrMaterial& m) noexcept {
    return (m.blend_mode == T1BlendMode::WeightedOit);
}

[[nodiscard]] inline constexpr bool t1_mat_is_translucent(const T1PbrMaterial& m) noexcept {
    return (m.blend_mode == T1BlendMode::AlphaBlend) || (m.blend_mode == T1BlendMode::WeightedOit) ||
           ((m.flags & (T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_WATER)) != 0u);
}

[[nodiscard]] inline constexpr bool t1_mat_is_double_sided(const T1PbrMaterial& m) noexcept {
    return (m.flags & T1_MAT_FLAG_DOUBLE_SIDED) != 0u;
}

[[nodiscard]] inline constexpr T1PbrMaterial t1_normalize_material(T1PbrMaterial m) noexcept {
    if (m.blend_mode == T1BlendMode::AlphaMask) {
        m.flags |= T1_MAT_FLAG_ALPHA_MASK;
    } else if (m.blend_mode == T1BlendMode::AlphaBlend || m.blend_mode == T1BlendMode::WeightedOit) {
        m.flags |= T1_MAT_FLAG_TRANSLUCENT;
    } else if ((m.flags & T1_MAT_FLAG_ALPHA_MASK) != 0u && m.blend_mode == T1BlendMode::Opaque) {
        m.blend_mode = T1BlendMode::AlphaMask;
    } else if ((m.flags & (T1_MAT_FLAG_TRANSLUCENT | T1_MAT_FLAG_WATER)) != 0u && m.blend_mode == T1BlendMode::Opaque) {
        m.blend_mode = T1BlendMode::AlphaBlend;
    }
    return m;
}

// =========================================================================
// 3B. Custom Material Shader & Custom Full-Screen Pass Descriptions
// =========================================================================
enum class T1CustomMaterialMode : uint32_t {
    SurfacePbr = 0u, // User eval_custom_surface(...) writes PBR G-Buffer (receives clustered lighting + shadows)
    UnlitColor = 1u, // User eval_custom_surface(...) outputs direct linear color (bypasses PBR lighting)
    CustomBsdf = 2u, // User eval_custom_surface(...) + per-light eval_custom_bsdf(...) with clustered area lights & PCSS
};

struct T1CustomMaterialShaderDesc {
    std::string          msl_source;
    T1CustomMaterialMode mode         = T1CustomMaterialMode::SurfacePbr;
    bool                 alpha_mask   = false;
    bool                 double_sided = false;
    std::string          label;
    T1BlendMode          blend_mode   = T1BlendMode::Opaque;
    std::string          glsl_source; // Vulkan GLSL 460 custom shader source (parallel to msl_source on Metal)
};

enum class T1CustomFullscreenStage : uint32_t {
    PostTonemapBeforeUi = 0u, // Runs after 3D lighting/tonemap (LDR sRGB input/output) and before 2D UI overlay
    PreTonemapHdr       = 1u, // Runs on linear HDR 3D color before ACES tonemap and before 2D UI overlay
};

struct T1CustomFullscreenPassDesc {
    std::string             msl_source;
    T1CustomFullscreenStage stage                = T1CustomFullscreenStage::PostTonemapBeforeUi;
    std::string             label;
    bool                    use_extended_context = false; // true => calls eval_custom_fullscreen_ex(T1FullscreenContext, ...)
    std::string             glsl_source; // Vulkan GLSL 460 custom fullscreen source (parallel to msl_source on Metal)
};

struct alignas(16) T1CustomUserParamsGpu {
    float user_params[16][4] = {};
};
static_assert(sizeof(T1CustomUserParamsGpu) == 256, "T1CustomUserParamsGpu must be 256 bytes");
static_assert(alignof(T1CustomUserParamsGpu) == 16);

// Fixed 256-byte POD surface material bytecode (16B header + 30 x 8B instructions).
// Exact binary parity with ae::surf::SurfProgram256 and GLSL AeSurfProgram256Gpu.
struct alignas(16) AeSurfProgram256 {
    uint32_t header[4] = {0u, 0u, 0u, 0u};
    uint32_t inst[60]  = {};
};
static_assert(sizeof(AeSurfProgram256) == 256, "AeSurfProgram256 must be exactly 256 bytes");
static_assert(alignof(AeSurfProgram256) == 16, "AeSurfProgram256 must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<AeSurfProgram256>);

// =========================================================================
// 4. Instance & Light GPU Tables
// =========================================================================
inline constexpr uint32_t T1_INST_FLAG_CAST_SHADOW       = 1u << 0;
inline constexpr uint32_t T1_INST_FLAG_RECEIVE_SHADOW    = 1u << 1;
inline constexpr uint32_t T1_INST_FLAG_IS_ACTOR          = 1u << 2;
inline constexpr uint32_t T1_INST_FLAG_IS_TERRAIN        = 1u << 3;
inline constexpr uint32_t T1_INST_FLAG_TRANSLUCENT_SKIP  = 1u << 7; // Skip from opaque GPU cull/VisBuf (drawn in T3 translucent)
inline constexpr uint32_t T1_INST_FLAG_EXACT_SKIN_BOUNDS = 1u << 8; // Always frustum-cull skinned actor by local bound*transform (disable world-baked origin heuristic)

// Portable IEEE-754 float32 -> float16 bit-packing (matches GLSL packHalf2x16 / unpackHalf2x16)
[[nodiscard]] inline uint16_t ae_float_to_f16(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                 // Inf
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127 + 15;
    if (unbiased >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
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

[[nodiscard]] inline uint32_t ae_pack_half2x16(float a, float b) noexcept {
    return static_cast<uint32_t>(ae_float_to_f16(a)) |
           (static_cast<uint32_t>(ae_float_to_f16(b)) << 16u);
}

// =========================================================================
// 4B. Compact GPU-Driven SoA Instance Table (48B Transform + 32B Meta)
//     Supports up to 65,536 instances with dirty-slot delta patching via AsyncUploadRing.
// =========================================================================
struct alignas(16) AeMat3x4 {
    float r0[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // row 0: (m00, m01, m02, tx)
    float r1[4] = {0.0f, 1.0f, 0.0f, 0.0f}; // row 1: (m10, m11, m12, ty)
    float r2[4] = {0.0f, 0.0f, 1.0f, 0.0f}; // row 2: (m20, m21, m22, tz)
};
static_assert(sizeof(AeMat3x4) == 48, "AeMat3x4 must be exactly 48 bytes");
static_assert(alignof(AeMat3x4) == 16, "AeMat3x4 must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<AeMat3x4>);

[[nodiscard]] inline AeMat3x4 ae_mat3x4_from_col_major(const float m[16]) noexcept {
    AeMat3x4 out{};
    out.r0[0] = m[0]; out.r0[1] = m[4]; out.r0[2] = m[8];  out.r0[3] = m[12];
    out.r1[0] = m[1]; out.r1[1] = m[5]; out.r1[2] = m[9];  out.r1[3] = m[13];
    out.r2[0] = m[2]; out.r2[1] = m[6]; out.r2[2] = m[10]; out.r2[3] = m[14];
    return out;
}

[[nodiscard]] inline AeMat3x4 ae_mat3x4_from_trs(float tx, float ty, float tz,
                                                 float sx = 1.0f, float sy = 1.0f, float sz = 1.0f,
                                                 float yaw_rad = 0.0f) noexcept {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    AeMat3x4 out{};
    out.r0[0] =  c * sx; out.r0[1] = 0.0f; out.r0[2] = s * sz; out.r0[3] = tx;
    out.r1[0] =  0.0f;   out.r1[1] = sy;   out.r1[2] = 0.0f;   out.r1[3] = ty;
    out.r2[0] = -s * sx; out.r2[1] = 0.0f; out.r2[2] = c * sz; out.r2[3] = tz;
    return out;
}

struct alignas(16) AeGpuInstanceMeta {
    uint32_t mesh_id           = 0u;
    uint32_t material_override = T1_INVALID_INDEX;
    uint32_t object_id         = 1u;
    uint32_t flags             = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    uint32_t skin_pose_offset  = T1_INVALID_INDEX;
    uint32_t draw_index        = 0u;
    uint32_t tint_rg_f16       = 0x3C003C00u; // packHalf2x16(1.0, 1.0)
    uint32_t tint_ba_f16       = 0x3C003C00u; // packHalf2x16(1.0, 1.0)

    void set_tint(float r, float g, float b, float a = 1.0f) noexcept {
        tint_rg_f16 = ae_pack_half2x16(r, g);
        tint_ba_f16 = ae_pack_half2x16(b, a);
    }
};
static_assert(sizeof(AeGpuInstanceMeta) == 32, "AeGpuInstanceMeta must be exactly 32 bytes");
static_assert(alignof(AeGpuInstanceMeta) == 16, "AeGpuInstanceMeta must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<AeGpuInstanceMeta>);

struct AeSceneDeltaBatch {
    uint32_t                 total_instances    = 0u;    // Active slots [0..total_instances-1] in GPU SoA table
    bool                     reset_prev_xforms  = false; // Snap prev_xforms = curr_xforms on frame 0 / camera cut
    // Optional initial/full upload [0..full_count-1]
    const AeMat3x4*          full_xforms        = nullptr;
    const AeMat3x4*          full_prev_xforms   = nullptr;
    const AeGpuInstanceMeta* full_metas         = nullptr;
    uint32_t                 full_count         = 0u;
    // Dirty-slot delta patch (O(dirty_count) CPU & PCIe bandwidth!)
    const uint32_t*          dirty_indices      = nullptr;
    const AeMat3x4*          dirty_xforms       = nullptr;
    const AeGpuInstanceMeta* dirty_metas        = nullptr; // Optional: nullptr preserves existing slot metadata
    uint32_t                 dirty_count        = 0u;
};

struct alignas(16) AeGpuMeshDesc {
    float    bound_sphere[4]    = {0.0f, 0.0f, 0.0f, 1.0f}; // local xyz, radius
    uint32_t vertex_offset      = 0u;
    uint32_t vertex_count       = 0u;
    uint32_t index_offset       = 0u;
    uint32_t index_count        = 0u;
    uint32_t meshlet_offset     = 0u;
    uint32_t meshlet_count      = 0u;
    uint32_t is_skinned         = 0u;
    uint32_t skin_slot          = T1_INVALID_INDEX;
    uint32_t bind_offset        = 0u;
    uint32_t prev_vertex_offset = T1_INVALID_INDEX;
    uint32_t bone_count         = 0u;
    uint32_t pad0               = 0u;
};
static_assert(sizeof(AeGpuMeshDesc) == 64, "AeGpuMeshDesc must be 64 bytes");
static_assert(alignof(AeGpuMeshDesc) == 16);

struct alignas(16) AeGpuSkinJob {
    uint32_t bind_offset        = 0u;
    uint32_t out_vertex_offset  = 0u;
    uint32_t prev_vertex_offset = T1_INVALID_INDEX;
    uint32_t vertex_count       = 0u;
    uint32_t bone_offset        = 0u;
    uint32_t bone_count         = 32u;
    uint32_t global_vert_base   = 0u;
    uint32_t pad0               = 0u;
};
static_assert(sizeof(AeGpuSkinJob) == 32, "AeGpuSkinJob must be 32 bytes");
static_assert(alignof(AeGpuSkinJob) == 16);

struct alignas(16) AeGpuCullUbo {
    float    frustum[6][4]         = {};
    float    csm_frustum[3][6][4]  = {};
    uint32_t instance_count        = 0u;
    uint32_t mesh_count            = 0u;
    uint32_t skin_mesh_count       = 0u;
    uint32_t max_global_meshlets   = 0u;
    uint32_t enable_csm            = 1u;
    uint32_t enable_char_shadows   = 1u;
    uint32_t total_bones_capacity  = 0u;
    uint32_t pad0                  = 0u;
};
static_assert(sizeof(AeGpuCullUbo) == 416, "AeGpuCullUbo must be 416 bytes");
static_assert(alignof(AeGpuCullUbo) == 16);

struct alignas(16) AeGpuCullStats {
    uint32_t visible_main    = 0u;
    uint32_t visible_shadow  = 0u;
    uint32_t total_skinned   = 0u;
    uint32_t visible_skinned = 0u;
    uint32_t main_buckets    = 0u;
    uint32_t shadow_buckets  = 0u;
    uint32_t skin_job_count  = 0u;
    uint32_t skin_total_verts = 0u;
};
static_assert(sizeof(AeGpuCullStats) == 32, "AeGpuCullStats must be 32 bytes");
static_assert(alignof(AeGpuCullStats) == 16);

struct alignas(16) T2WgSummaryGpu {
    uint32_t inst_count = 0u;
    uint32_t item_count = 0u;
    uint32_t ml_count   = 0u;
    uint32_t pad0       = 0u;
};
static_assert(sizeof(T2WgSummaryGpu) == 16, "T2WgSummaryGpu must be 16 bytes");

struct alignas(16) T1InstanceGpu {
    float    model[16]         = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    float    prev_model[16]    = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    uint32_t object_id         = 1u;               // Written to R32_UINT ObjectID target (0 = sky)
    uint32_t material_override = T1_INVALID_INDEX; // If != T1_INVALID_INDEX, overrides vertex material_index
    uint32_t flags             = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    uint32_t skin_slot         = T1_INVALID_INDEX;
    float    color_tint[4]     = {1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(T1InstanceGpu) == 160, "T1InstanceGpu must be 160 bytes");
static_assert(alignof(T1InstanceGpu) == 16);

struct alignas(16) T1LightGpu {
    float    pos_radius[4]       = {0.0f, 10.0f, 0.0f, 0.0f};  // xyz = world pos, w = physical source radius (m)
    float    dir_range[4]        = {0.0f, -1.0f, 0.0f, 50.0f}; // xyz = direction, w = range (m)
    float    color_intensity[4]  = {1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t light_type          = 0u; // 0 = directional, 1 = point, 2 = spot
    float    cos_inner           = 0.9f;
    float    cos_outer           = 0.8f;
    uint32_t flags               = 0u; // bit 0 = T1_LIGHT_FLAG_NO_SHADOW; bits 1..2 = T1AreaLightShape
    float    area_tangent_len[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // xyz = unit tangent axis, w = tube length or rect width (m)
    float    area_dims[4]        = {0.0f, 0.0f, 0.0f, 0.0f}; // x = rect height (m), y = shadow_near_m (0=default), z = volumetric, w = reserved
};
static_assert(sizeof(T1LightGpu) == 96, "T1LightGpu must be 96 bytes");
static_assert(alignof(T1LightGpu) == 16);
using T1GpuLight = T1LightGpu;

// =========================================================================
// 4C. Unified Local Light Shadow Atlas GPU Table (Point 6-face + Spot 1-tile)
// =========================================================================
struct alignas(16) T1LocalShadowViewGpu {
    float view_proj[16]     = {}; // Light view-projection matrix (standard [0,1] depth: near=0, far=1)
    float frustum[6][4]     = {}; // 6 normalized frustum planes for GPU per-view culling
    float atlas_uv_rect[4]  = {}; // xy = tile_min_uv, zw = tile_size_uv in [0,1]
    float ndc_scale_bias[4] = {}; // xy = atlas NDC scale, zw = atlas NDC center bias
    float depth_params[4]   = {}; // x = z_near, y = z_far, z = inv_atlas_res, w = tan_half_fov
};
static_assert(sizeof(T1LocalShadowViewGpu) == 208, "T1LocalShadowViewGpu must be 208 bytes");
static_assert(alignof(T1LocalShadowViewGpu) == 16);

struct alignas(16) T1LocalShadowLightGpu {
    float    pos_range[4] = {}; // xyz = light world pos, w = range
    uint32_t first_view   = 0u;
    uint32_t view_count   = 0u; // 1 = spot, 6 = point
    uint32_t light_index  = 0u;
    uint32_t pad0         = 0u;
};
static_assert(sizeof(T1LocalShadowLightGpu) == 32, "T1LocalShadowLightGpu must be 32 bytes");
static_assert(alignof(T1LocalShadowLightGpu) == 16);

struct alignas(16) T1LocalShadowTableGpu {
    uint32_t              header[4] = {}; // x = active_view_count, y = active_light_count, z = tile_res, w = atlas_res
    uint32_t              light_shadow_map[T1_MAX_LIGHTS] = {}; // [0..15]=first_view (0xFFFF=none), [16..23]=view_count
    T1LocalShadowLightGpu shadow_lights[T1_LOCAL_SHADOW_MAX_LIGHTS] = {};
    T1LocalShadowViewGpu  views[T1_LOCAL_SHADOW_MAX_VIEWS] = {};
};
static_assert(sizeof(T1LocalShadowTableGpu) == 23568, "T1LocalShadowTableGpu must be 23568 bytes");
static_assert(alignof(T1LocalShadowTableGpu) == 16);

// =========================================================================
// 5. Caller-Supplied Scene Atmosphere & Frame Uniforms (zero hardcoded look!)
// =========================================================================
// Camera projection override (C15: true Reversed-Z orthographic projection with 0.000 foreshortening;
// default-initialized to perspective so all existing callers and Metal T1 stay 100% untouched).
struct T1CameraProjection {
    bool  is_ortho          = false;
    float ortho_half_height = 2.0f; // Half-height in world meters (half_width = ortho_half_height * aspect)
};

// Shading modes encoded in T1FrameUbo::ambient_ground[3] (0-byte UBO layout change).
inline constexpr uint32_t T1_SHADE_MODE_PBR                  = 0u;
inline constexpr uint32_t T1_SHADE_MODE_CLAY                 = 1u; // Neutral gray albedo=0.5 clay shading
inline constexpr uint32_t T1_SHADE_MODE_SILHOUETTE           = 2u; // Pure white (ObjectID>0) / pure black (sky)
inline constexpr uint32_t T1_SHADE_MODE_SILHOUETTE_CLAY_SPLIT= 3u; // Left half silhouette, right half clay

struct T1SceneAtmosphere {
    // Default atmosphere has zero unsolicited ambient, sky, or fog emission so an unlit room renders true dark.
    // Call T1SceneAtmosphere::outdoor_preset() for an outdoor sky/ground hemisphere preset.
    float sky_horizon[3]    = {0.0f, 0.0f, 0.0f};
    float cloud_strength    = 0.0f;
    float sky_zenith[3]     = {0.0f, 0.0f, 0.0f};
    float sun_disc_strength = 0.0f;
    float fog_color[3]      = {0.0f, 0.0f, 0.0f};
    float fog_density       = 0.0f;
    float ambient_ground[3] = {0.0f, 0.0f, 0.0f};
    float ambient_sky[3]    = {0.0f, 0.0f, 0.0f};
    float ambient_intensity = 1.0f;
    float exposure          = 1.0f;
    float sscs_length_m     = 0.38f;
    float sscs_thickness    = 0.08f;
    float sscs_strength     = 0.88f;
    float csm_splits[3]     = {6.5f, 18.0f, 55.0f};
    float csm_bias          = 0.0008f;
    // Data-driven T3 volumetric, GI, and water parameters (zero hardcoded look in engine/modules/gfx)
    float vol_scattering      = 0.016f;
    float vol_anisotropy      = 0.62f;
    float vol_max_dist        = 42.0f;
    float vol_height_falloff  = 0.0f;  // 0 = uniform density (no unsolicited Y=0 height fog)
    float vol_turbulence      = 0.0f;  // 0 = clean smooth medium (no unsolicited 3D noise)
    float vol_base_height     = 0.0f;
    float gi_strength         = 1.0f;
    float sun_angular_rad     = 0.024f;
    float water_ior           = 1.333f;
    float water_absorption[3] = {0.42f, 0.14f, 0.07f};
    float water_wave_scale    = 2.6f;
    float water_wave_strength = 0.14f;
    float sharpen_strength    = 0.18f;

    [[nodiscard]] static constexpr T1SceneAtmosphere outdoor_preset() noexcept {
        T1SceneAtmosphere a{};
        a.sky_horizon[0]    = 0.16f; a.sky_horizon[1]    = 0.22f; a.sky_horizon[2]    = 0.30f;
        a.cloud_strength    = 0.12f;
        a.sky_zenith[0]     = 0.05f; a.sky_zenith[1]     = 0.09f; a.sky_zenith[2]     = 0.16f;
        a.sun_disc_strength = 0.65f;
        a.fog_color[0]      = 0.14f; a.fog_color[1]      = 0.18f; a.fog_color[2]      = 0.24f;
        a.fog_density       = 0.008f;
        a.ambient_ground[0] = 0.08f; a.ambient_ground[1] = 0.08f; a.ambient_ground[2] = 0.09f;
        a.ambient_sky[0]    = 0.18f; a.ambient_sky[1]    = 0.22f; a.ambient_sky[2]    = 0.28f;
        a.ambient_intensity = 1.0f;
        a.exposure          = 1.0f;
        return a;
    }
};

struct alignas(16) T1FrameUbo {
    float    view[16]             = {};
    float    proj[16]             = {};
    float    view_proj[16]        = {};
    float    inv_view_proj[16]    = {};
    float    csm_vp[3][16]        = {};
    float    csm_splits[4]        = {6.5f, 18.0f, 55.0f, 0.0008f};
    float    cam_pos[4]           = {};
    float    sun_dir[4]           = {0.4f, 0.8f, 0.4f, 0.0f}; // w=0.0f: no implicit directional sun unless submitted
    float    sun_color[4]         = {1.0f, 0.96f, 0.90f, 1.0f};
    float    sky_horizon[4]       = {};
    float    sky_zenith[4]        = {};
    float    fog_color_density[4] = {};
    float    ambient_ground[4]    = {};
    float    ambient_sky[4]       = {};
    float    post_params[4]       = {1.0f, 0.38f, 0.08f, 0.88f};
    uint32_t dims_counts[4]       = {0u, 0u, 0u, 0u}; // w, h, light_count, instance_count
    uint32_t flags_pad[4]         = {1u, 1u, 1536u, 0u}; // enable_csm, enable_sscs, csm_res, ui_cmd_count
};
static_assert(sizeof(T1FrameUbo) == 640, "T1FrameUbo must be 640 bytes");
static_assert(alignof(T1FrameUbo) == 16);

// =========================================================================
// 6. 2D UTF-8 Hangul MSDF/SDF UI Overlay Draw Command (1:1 with ae::ui)
// =========================================================================
inline constexpr uint32_t T1_UI_CMD_RECT       = 0u;
inline constexpr uint32_t T1_UI_CMD_IMAGE      = 1u;
inline constexpr uint32_t T1_UI_CMD_TEXT_GLYPH = 2u;

inline constexpr uint32_t T1_UI_FLAG_SDF_R8    = 1u << 0;
inline constexpr uint32_t T1_UI_FLAG_MSDF_RGB8 = 1u << 1;

struct alignas(16) T1UiDrawCmdGpu {
    uint32_t kind             = T1_UI_CMD_RECT;
    uint32_t flags            = 0u;
    uint32_t texture_id       = 0u;
    uint32_t color_rgba8      = 0xFFFFFFFFu;
    float    rect[4]          = {0.0f, 0.0f, 0.0f, 0.0f};      // x, y, w, h (px)
    float    clip_rect[4]     = {0.0f, 0.0f, 4096.0f, 4096.0f};// x, y, w, h (px)
    float    uv_rect[4]       = {0.0f, 0.0f, 1.0f, 1.0f};      // u0, v0, du, dv
    uint32_t border_rgba8     = 0u;
    float    border_width_px  = 0.0f;
    float    corner_radius_px = 0.0f;
    float    sdf_px_range     = 3.0f;
    float    extra[4]         = {2048.0f, 2048.0f, 0.0f, 0.0f}; // atlas_w, atlas_h, pad, pad
};
static_assert(sizeof(T1UiDrawCmdGpu) == 96, "T1UiDrawCmdGpu must be 96 bytes");
static_assert(alignof(T1UiDrawCmdGpu) == 16);

// =========================================================================
// 7. GPU Diagnostics, Submission Ledger & Per-Frame Timing
// =========================================================================
enum class SubmissionDropReason : uint32_t {
    None                 = 0u,
    InstanceCap          = 1u,
    InvalidMesh          = 2u,
    InvalidMaterial      = 3u,
    NonFiniteTransform   = 4u,
    MeshletCap           = 5u,
    SkinOob              = 6u,
    UiCap                = 7u,
    UiTexOob             = 8u,
    MaterialTexOob       = 9u,
    LightCap             = 10u,
};

inline const char* submission_drop_reason_name(SubmissionDropReason r) noexcept {
    switch (r) {
        case SubmissionDropReason::None:               return "NONE";
        case SubmissionDropReason::InstanceCap:        return "INSTANCE_CAP_EXCEEDED";
        case SubmissionDropReason::InvalidMesh:        return "INVALID_MESH_ID";
        case SubmissionDropReason::InvalidMaterial:    return "INVALID_MATERIAL_ID";
        case SubmissionDropReason::NonFiniteTransform: return "NON_FINITE_TRANSFORM";
        case SubmissionDropReason::MeshletCap:         return "MESHLET_CAP_EXCEEDED";
        case SubmissionDropReason::SkinOob:            return "SKIN_POSE_OOB";
        case SubmissionDropReason::UiCap:              return "UI_CMD_CAP_EXCEEDED";
        case SubmissionDropReason::UiTexOob:           return "UI_TEXTURE_SLOT_OOB";
        case SubmissionDropReason::MaterialTexOob:     return "MATERIAL_TEXTURE_SLOT_OOB";
        case SubmissionDropReason::LightCap:           return "LIGHT_CAP_EXCEEDED";
    }
    return "UNKNOWN";
}

struct SubmissionFirstError {
    SubmissionDropReason reason            = SubmissionDropReason::None;
    uint32_t             submission_index  = 0u;
    uint32_t             object_or_elem_id = 0u;
    uint32_t             offending_id      = 0u;
    uint32_t             limit_or_size     = 0u;
};

struct SubmissionLedger {
    uint32_t             submitted_3d                 = 0u;
    uint32_t             accepted_3d                  = 0u;
    uint32_t             dropped_instance_cap         = 0u;
    uint32_t             dropped_invalid_mesh         = 0u;
    uint32_t             dropped_invalid_material     = 0u;
    uint32_t             dropped_non_finite_transform = 0u;
    uint32_t             dropped_meshlet_cap          = 0u;
    uint32_t             dropped_skin_oob             = 0u;
    uint32_t             submitted_2d                 = 0u;
    uint32_t             accepted_2d                  = 0u;
    uint32_t             dropped_ui_cap               = 0u;
    uint32_t             dropped_ui_tex_oob           = 0u;
    uint32_t             submitted_lights             = 0u;
    uint32_t             dropped_light_cap            = 0u;
    uint32_t             dropped_material_tex_oob     = 0u;
    SubmissionFirstError first_error{};

    [[nodiscard]] uint32_t total_dropped() const noexcept {
        return dropped_instance_cap + dropped_invalid_mesh + dropped_invalid_material +
               dropped_non_finite_transform + dropped_meshlet_cap + dropped_skin_oob +
               dropped_ui_cap + dropped_ui_tex_oob + dropped_light_cap +
               dropped_material_tex_oob;
    }
    [[nodiscard]] bool has_drops() const noexcept { return total_dropped() != 0u; }

    void record_first_error(SubmissionDropReason r, uint32_t sub_idx,
                            uint32_t obj_id, uint32_t off_id, uint32_t lim) noexcept {
        if (first_error.reason == SubmissionDropReason::None) {
            first_error.reason            = r;
            first_error.submission_index  = sub_idx;
            first_error.object_or_elem_id = obj_id;
            first_error.offending_id      = off_id;
            first_error.limit_or_size     = lim;
        }
    }
};
static_assert(std::is_trivially_copyable_v<SubmissionLedger>,
              "SubmissionLedger must remain fixed-size with zero heap allocations");

struct alignas(16) T1DiagStatsGpu {
    uint32_t nan_inf_count        = 0u;
    uint32_t csm_shadowed_pixels  = 0u;
    uint32_t sscs_shadowed_pixels = 0u;
    uint32_t overflow_count       = 0u; // Cluster / local-shadow / GPU table overflow counter
};
static_assert(sizeof(T1DiagStatsGpu) == 16);

struct T1FrameStats {
    QualityTier active_tier        = QualityTier::T1;
    double      skin_gpu_ms        = 0.0;
    double      csm_gpu_ms         = 0.0;
    double      raster_gpu_ms      = 0.0;
    double      hiz_visbuf_gpu_ms  = 0.0;
    double      resolve_gpu_ms     = 0.0;
    double      blas_tlas_gpu_ms   = 0.0;
    double      rq_shadow_gpu_ms   = 0.0;
    double      rq_gi_gpu_ms       = 0.0;
    double      shade_gpu_ms       = 0.0;
    double      translucent_gpu_ms = 0.0;
    double      froxel_gpu_ms      = 0.0;
    double      taa_upscale_gpu_ms = 0.0;
    double      ui_gpu_ms          = 0.0;
    double      copy_gpu_ms        = 0.0;
    double      total_gpu_ms       = 0.0;
    double      wall_ms            = 0.0;
    double      cpu_submit_ms      = 0.0;
    double      cull_gpu_ms        = 0.0;
    double      cluster_gpu_ms     = 0.0;
    double      ui_bin_gpu_ms      = 0.0;
    uint32_t    nan_inf_count        = 0u;
    uint32_t    resource_error_count = 0u;
    uint32_t    overflow_count       = 0u;
    uint32_t    draw_count           = 0u;
    uint32_t    triangle_count     = 0u;
    uint32_t    total_instances          = 0u;
    uint32_t    visible_main_instances   = 0u;
    uint32_t    visible_shadow_instances = 0u;
    uint32_t    total_skinned_actors     = 0u;
    uint32_t    visible_skinned_actors   = 0u;
    uint32_t    dirty_instance_count     = 0u;
    uint32_t    draw_bucket_count        = 0u;
    uint32_t    total_meshlets     = 0u;
    uint32_t    visible_meshlets   = 0u;
    uint32_t    frustum_culled_meshlets  = 0u;
    uint32_t    cone_culled_meshlets     = 0u;
    uint32_t    hiz_culled_meshlets      = 0u;
    uint32_t    hiz_disoccluded_meshlets = 0u;
    uint32_t    visible_triangles  = 0u;
    uint32_t    skinned_actor_count = 0u;
    uint32_t    active_light_count = 0u;
    uint32_t    ui_cmd_count       = 0u;
    uint32_t    output_width       = 0u;
    uint32_t    output_height      = 0u;
    bool        readback_executed  = false;
    bool        presented          = false;
    SubmissionLedger ledger{};
    std::string frame_sha256;
    std::string object_id_sha256;
    std::string depth_sha256;
};

// =========================================================================
// 8. T2 / T3 Layer GPU Structs (Exact ABI parity with shaders/t2_t3_common.glsl)
// =========================================================================
struct alignas(16) T2MeshletGpu {
    uint32_t vertex_offset   = 0u; // offset in meshlet_verts[] (mesh-local vertex indices)
    uint32_t tri_word_offset = 0u; // offset in packed meshlet_tris[] (4 uint8 indices per uint32)
    uint32_t vertex_count    = 0u;
    uint32_t tri_count       = 0u;
    float    bound_sphere[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // local xyz, radius
    float    cone_apex[4]    = {0.0f, 0.0f, 0.0f, 0.0f}; // local xyz, pad
    float    cone_axis_cut[4]= {0.0f, 1.0f, 0.0f, 1.0f}; // local axis xyz, cutoff (>=0.99 disables cone cull)
};
static_assert(sizeof(T2MeshletGpu) == 64, "T2MeshletGpu must be 64 bytes");

struct alignas(16) T2InstanceGpu {
    float    model[16]           = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float    prev_model[16]      = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float    bound_sphere[4]     = {0.0f, 0.0f, 0.0f, 1.0f}; // world xyz, radius
    uint32_t object_id           = 1u;
    uint32_t material_override   = T1_INVALID_INDEX;
    uint32_t flags               = T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW;
    uint32_t vertex_offset       = 0u; // slice in unified_vbo_
    uint32_t prev_vertex_offset  = T1_INVALID_INDEX; // slice in unified_prev_vbo_ (for skinned motion vectors)
    uint32_t meshlet_offset      = 0u;
    uint32_t meshlet_count       = 0u;
    uint32_t global_meshlet_base = 0u;
    float    color_tint[4]       = {1.0f, 1.0f, 1.0f, 1.0f};
    float    uniform_scale       = 1.0f;
    uint32_t index_offset        = 0u; // slice in unified_ibo_ (for T3 ray query hit lookup)
    uint32_t draw_index          = 0u; // 0-based draw index in frame draw_table_3d (for R3-B causal reverse query)
    uint32_t pad1                = 0u;
};
static_assert(sizeof(T2InstanceGpu) == 208, "T2InstanceGpu must be 208 bytes");

struct alignas(16) T2TaskWorkItemGpu {
    uint32_t instance_id   = 0u;
    uint32_t first_meshlet = 0u;
    uint32_t meshlet_count = 0u;
    uint32_t pad0          = 0u;
};
static_assert(sizeof(T2TaskWorkItemGpu) == 16);

struct T2Pass2CandidateGpu {
    uint32_t instance_id   = 0u;
    uint32_t local_meshlet = 0u;
};
static_assert(sizeof(T2Pass2CandidateGpu) == 8);

struct alignas(16) T2CullStatsGpu {
    uint32_t visible_instances       = 0u;
    uint32_t task_workgroups         = 0u;
    uint32_t frustum_culled_meshlets = 0u;
    uint32_t cone_culled_meshlets    = 0u;
    uint32_t hiz_pass1_occluded      = 0u;
    uint32_t hiz_pass2_disoccluded   = 0u;
    uint32_t hiz_final_culled        = 0u;
    uint32_t visible_meshlets        = 0u;
    uint32_t visible_triangles       = 0u;
    uint32_t pass2_candidate_count   = 0u;
    uint32_t nan_inf_count           = 0u;
    uint32_t overflow_count          = 0u;
};
static_assert(sizeof(T2CullStatsGpu) == 48);

struct alignas(16) T2TierFrameUbo {
    float    prev_view[16]          = {};
    float    prev_proj[16]          = {};
    float    unjittered_vp[16]      = {};
    float    prev_unjittered_vp[16] = {};
    float    frustum[6][4]          = {};
    float    jitter_ndc[4]          = {}; // xy=curr jitter ndc, zw=prev jitter ndc
    float    proj_params[4]         = {}; // x=z_near, y=z_far, z=p00, w=p11
    float    vol_params[4]          = {}; // x=vol_scattering, y=vol_anisotropy, z=vol_max_dist, w=gi_strength
    float    water_params[4]        = {}; // x=ior, y=wave_scale, z=wave_strength, w=sun_angular_rad
    float    water_absorb[4]        = {}; // rgb=absorption, w=sharpen_strength
    uint32_t hiz_dims[4]            = {}; // x=hiz_w, y=hiz_h, z=hiz_mips, w=frame_index
    uint32_t tier_flags[4]          = {}; // x=tier(1/2/3), y=enable_hiz, z=enable_cone, w=reset_temporal
    uint32_t out_dims[4]            = {}; // x=out_w, y=out_h, z=half_w, w=half_h
    uint32_t froxel_dims[4]         = {T3_FROXEL_W, T3_FROXEL_H, T3_FROXEL_D, 1u}; // w=gi_rays
    float    vol_extra[4]           = {0.0f, 0.0f, 0.0f, 0.0f}; // x=height_falloff, y=turbulence, z=base_height, w=sun_volumetric
};
static_assert(sizeof(T2TierFrameUbo) == 512, "T2TierFrameUbo must be 512 bytes");

struct alignas(16) T3RtInstanceMetaGpu {
    uint32_t vertex_offset     = 0u;
    uint32_t index_offset      = 0u;
    uint32_t material_override = T1_INVALID_INDEX;
    uint32_t flags             = 0u;
    float    color_tint[4]     = {1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(T3RtInstanceMetaGpu) == 32);

struct T1ReadbackData {
    uint32_t             width  = 0u;
    uint32_t             height = 0u;
    std::vector<uint8_t> rgba8;       // width * height * 4
    std::vector<uint32_t> object_id;  // width * height (0 = sky)
    std::vector<float>   depth;       // width * height (Reversed-Z D32F: Near=1, Far=0)
    std::vector<float>   shadow_mask; // width * height (0 = shadowed, 1 = lit)
};

} // namespace ae::gfx
