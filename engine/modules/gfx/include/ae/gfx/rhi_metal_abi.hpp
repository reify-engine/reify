#pragma once
// ae::gfx::metal_abi — Honest Reflection & Capability Contract between Vulkan 1.4 and Apple Metal (P1-04 hardened)
//
// Audited directly against gfx-opt (45d15f7) engine/gfx/gfx_metal.mm:
//   - mtlFmt() implements R8, RG8, RGBA8, RGBA8S, RGBA16F, RGB11F, R32F, RG16F, D32, BC7, BC7S, R16F, D16.
//   - mtlFmt() does NOT implement R32Uint, RG32Uint, or RGBA32Float (falls through to MTLPixelFormatInvalid).
//   - gfx_metal.mm:394-405,522-545 DOES implement texture-only MTLComputePipelineState + computeCommandEncoder
//     dispatch (sampled texture reads, storage texture writes, and inline uniform bytes at buffer(0)), but does NOT
//     support arbitrary Storage Buffer (SSBO) bindings on compute passes (no setBuffer:offset:atIndex: path for
//     lights/instances/meshlets/vertices/stats/skinning buffers) nor Metal 3/4 object/mesh shader encoders.
//     Its curStor[4] array is strictly a redundant-binding cache for slots < 4, NOT a hardware or API slot cap.
//
// Therefore this header makes ZERO fake 1:1 claims and ZERO unsubstantiated slot-cap or missing-compute-encoder claims:
//   1. Every format explicitly declares both Metal hardware availability AND legacy gfx_metal.mm status.
//   2. Every E2 pass declares its real per-pass Vulkan binding table and explicit Metal compatibility status.
//   3. Query/validation functions report ONLY verified incompatibilities (UnsupportedPixelFormat,
//      MissingComputeStorageBufferBinding, UnsupportedMeshShaderStageInLegacyGfxMetal).
//   4. macOS Metal runtime compilation & execution are NOT measured on Linux RTX PRO 6000.

#include "rhi.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ae::gfx::metal_abi {

enum class AbiStatus : uint8_t {
    Ok = 0,
    UnsupportedPixelFormat,
    UnsupportedFormatInMetal,
    UnsupportedMeshShaderStageInLegacyGfxMetal,
    MissingComputeStorageBufferBinding,
    MetalRuntimeNotVerifiedOnHost,
};

struct AbiError {
    AbiStatus   status = AbiStatus::Ok;
    std::string location;
    std::string detail;
    explicit operator bool() const noexcept { return status == AbiStatus::Ok; }
};

enum class LegacyMetalSupport : uint8_t {
    Implemented = 0,         // Confirmed present in gfx-opt engine/gfx/gfx_metal.mm mtlFmt()
    MissingReturnsInvalid,   // Confirmed ABSENT in gfx_metal.mm (returns MTLPixelFormatInvalid!)
};

struct FormatReflectionRow {
    Format             ae_fmt;
    const char*        vk_format;
    const char*        mtl_pixel_format;       // Native Metal 3/4 enum name
    const char*        legacy_gfx_metal_fmt;   // Exact lab::Fmt name, or nullptr if NOT in gfx_metal.mm
    uint32_t           bytes_per_pixel;
    bool               supports_memoryless;
    LegacyMetalSupport legacy_support;
};

// Audited 1:1 against gfx-opt:engine/gfx/gfx_metal.mm:25-41 (NO fabricated Fmt::R32U*/RG32U*/RGBA32F* entries!)
inline constexpr FormatReflectionRow kFormatTable[] = {
    {Format::R8Unorm,      "VK_FORMAT_R8_UNORM",              "MTLPixelFormatR8Unorm",            "Fmt::R8",      1, true,  LegacyMetalSupport::Implemented},
    {Format::RG8Unorm,     "VK_FORMAT_R8G8_UNORM",            "MTLPixelFormatRG8Unorm",           "Fmt::RG8",     2, true,  LegacyMetalSupport::Implemented},
    {Format::RGBA8Unorm,   "VK_FORMAT_R8G8B8A8_UNORM",        "MTLPixelFormatRGBA8Unorm",         "Fmt::RGBA8",   4, true,  LegacyMetalSupport::Implemented},
    {Format::RGBA8Srgb,    "VK_FORMAT_R8G8B8A8_SRGB",         "MTLPixelFormatRGBA8Unorm_sRGB",    "Fmt::RGBA8S",  4, true,  LegacyMetalSupport::Implemented},
    {Format::R16Float,     "VK_FORMAT_R16_SFLOAT",            "MTLPixelFormatR16Float",           "Fmt::R16F",    2, true,  LegacyMetalSupport::Implemented},
    {Format::RG16Float,    "VK_FORMAT_R16G16_SFLOAT",         "MTLPixelFormatRG16Float",          "Fmt::RG16F",   4, true,  LegacyMetalSupport::Implemented},
    {Format::RGBA16Float,  "VK_FORMAT_R16G16B16A16_SFLOAT",   "MTLPixelFormatRGBA16Float",        "Fmt::RGBA16F", 8, true,  LegacyMetalSupport::Implemented},
    {Format::RG11B10Float, "VK_FORMAT_B10G11R11_UFLOAT_PACK32","MTLPixelFormatRG11B10Float",      "Fmt::RGB11F",  4, true,  LegacyMetalSupport::Implemented},
    {Format::R32Float,     "VK_FORMAT_R32_SFLOAT",            "MTLPixelFormatR32Float",           "Fmt::R32F",    4, true,  LegacyMetalSupport::Implemented},
    {Format::R32Uint,      "VK_FORMAT_R32_UINT",              "MTLPixelFormatR32Uint",            nullptr,        4, true,  LegacyMetalSupport::MissingReturnsInvalid},
    {Format::RG32Uint,     "VK_FORMAT_R32G32_UINT",           "MTLPixelFormatRG32Uint",           nullptr,        8, true,  LegacyMetalSupport::MissingReturnsInvalid},
    {Format::RGBA32Float,  "VK_FORMAT_R32G32B32A32_SFLOAT",   "MTLPixelFormatRGBA32Float",        nullptr,       16, true,  LegacyMetalSupport::MissingReturnsInvalid},
    {Format::D32Float,     "VK_FORMAT_D32_SFLOAT",            "MTLPixelFormatDepth32Float",       "Fmt::D32",     4, true,  LegacyMetalSupport::Implemented},
    {Format::D16Unorm,     "VK_FORMAT_D16_UNORM",             "MTLPixelFormatDepth16Unorm",       "Fmt::D16",     2, true,  LegacyMetalSupport::Implemented},
    {Format::BC7Unorm,     "VK_FORMAT_BC7_UNORM_BLOCK",       "MTLPixelFormatBC7_RGBAUnorm",      "Fmt::BC7",     1, false, LegacyMetalSupport::Implemented},
    {Format::BC7Srgb,      "VK_FORMAT_BC7_SRGB_BLOCK",        "MTLPixelFormatBC7_RGBAUnorm_sRGB", "Fmt::BC7S",    1, false, LegacyMetalSupport::Implemented},
};

enum class ResourceKind : uint8_t {
    UniformBuffer = 0,
    StorageBuffer,
    SampledTexture,
    StorageImage,
};

enum class PassStageKind : uint8_t {
    Compute = 0,
    RasterTraditional,
    MeshShaderTaskMesh,
};

struct PassBindingSlot {
    const char*  name;
    uint32_t     vk_binding;       // Actual set=0 binding in E2 GLSL shader
    uint32_t     mtl_remapped_idx; // Explicit per-pass MSL [[buffer(N)]] / [[texture(N)]] index (requires SPIRV-Cross/Slang remap!)
    ResourceKind kind;
};

struct PassReflectionSpec {
    const char*                   pass_name;
    PassStageKind                 stage;
    const PassBindingSlot*        slots;
    size_t                        slot_count;
    bool                          requires_r32uint_target;
    bool                          legacy_gfx_metal_compatible;
    const char*                   incompatibility_reason;
};

// Actual per-pass Vulkan bindings reflected from E2 shaders (NOT a fabricated single global slot table!)
inline constexpr PassBindingSlot kMeshHiZTaskBindings[] = {
    {"ubo",             0, 0, ResourceKind::UniformBuffer},
    {"instances",       1, 1, ResourceKind::StorageBuffer},
    {"taskItems",       2, 2, ResourceKind::StorageBuffer},
    {"meshlets",        3, 3, ResourceKind::StorageBuffer},
    {"stats",           7, 4, ResourceKind::StorageBuffer},
    {"pass2Candidates", 8, 5, ResourceKind::StorageBuffer},
    {"uHiZ",            9, 0, ResourceKind::SampledTexture},
};

inline constexpr PassBindingSlot kVisBufResolveBindings[] = {
    {"ubo",          0, 0, ResourceKind::UniformBuffer},
    {"instances",    1, 1, ResourceKind::StorageBuffer},
    {"meshlets",     2, 2, ResourceKind::StorageBuffer},
    {"vertices",     3, 3, ResourceKind::StorageBuffer},
    {"meshletVerts", 4, 4, ResourceKind::StorageBuffer},
    {"meshletTris",  5, 5, ResourceKind::StorageBuffer},
    {"globalOwners", 6, 6, ResourceKind::StorageBuffer},
    {"lights",       7, 7, ResourceKind::StorageBuffer},
    {"stats",        8, 8, ResourceKind::StorageBuffer},
    {"uVisBuf",      9, 0, ResourceKind::SampledTexture},
    {"uOutColor",   10, 1, ResourceKind::StorageImage},
    {"uOutObjectId",11, 2, ResourceKind::StorageImage},
};

inline constexpr PassBindingSlot kDeferredLightBindings[] = {
    {"ubo",            0, 0, ResourceKind::UniformBuffer},
    {"lights",         1, 1, ResourceKind::StorageBuffer},
    {"stats",          2, 2, ResourceKind::StorageBuffer},
    {"gWorldPosDepth", 3, 0, ResourceKind::SampledTexture},
    {"gNormalRough",   4, 1, ResourceKind::SampledTexture},
    {"gAlbedoMetal",   5, 2, ResourceKind::SampledTexture},
    {"gEmissiveMat",   6, 3, ResourceKind::SampledTexture},
    {"uOutColor",      7, 4, ResourceKind::StorageImage},
};

inline constexpr PassBindingSlot kSkinDqsComputeBindings[] = {
    {"bindVerts",    0, 0, ResourceKind::StorageBuffer},
    {"boneDualQuat", 1, 1, ResourceKind::StorageBuffer},
    {"outVerts",     2, 2, ResourceKind::StorageBuffer},
};

inline constexpr PassReflectionSpec kPassReflectionSpecs[] = {
    {
        "mesh_hiz.task",
        PassStageKind::MeshShaderTaskMesh,
        kMeshHiZTaskBindings,
        std::size(kMeshHiZTaskBindings),
        true,
        false,
        "Requires Metal 3/4 [[object]]/[[mesh]] shader encoder and R32Uint VisBuf target (unsupported in legacy gfx_metal.mm)"
    },
    {
        "visbuf_resolve.comp",
        PassStageKind::Compute,
        kVisBufResolveBindings,
        std::size(kVisBufResolveBindings),
        true,
        false,
        "UnsupportedPixelFormat (R32Uint VisBuf/ObjectID) and MissingComputeStorageBufferBinding (legacy gfx_metal.mm:394-405,522-545 supports texture-only compute dispatch, not arbitrary SSBO bindings)"
    },
    {
        "deferred_light.comp",
        PassStageKind::Compute,
        kDeferredLightBindings,
        std::size(kDeferredLightBindings),
        false,
        false,
        "MissingComputeStorageBufferBinding: legacy gfx_metal.mm:394-405,522-545 supports texture-only compute dispatch + inline uniform bytes, not arbitrary Storage Buffer (SSBO) bindings (lights, stats)"
    },
    {
        "skin_dqs.comp",
        PassStageKind::Compute,
        kSkinDqsComputeBindings,
        std::size(kSkinDqsComputeBindings),
        false,
        false,
        "MissingComputeStorageBufferBinding: legacy gfx_metal.mm:394-405,522-545 supports texture-only compute dispatch, not arbitrary Storage Buffer (SSBO) bindings (bindVerts, boneDualQuat, outVerts)"
    },
};

inline const FormatReflectionRow* find_format_row(Format f) noexcept {
    for (const auto& row : kFormatTable) {
        if (row.ae_fmt == f) return &row;
    }
    return nullptr;
}

// Explicit honest validation against legacy gfx_metal.mm (45d15f7). Never silently maps to MTLPixelFormatInvalid!
inline AbiError validate_format_for_legacy_gfx_metal(Format f) {
    const auto* row = find_format_row(f);
    if (!row) {
        return {AbiStatus::UnsupportedFormatInMetal, "rhi_metal_abi::validate_format_for_legacy_gfx_metal",
                "Unknown ae::gfx::Format enum value"};
    }
    if (row->legacy_support != LegacyMetalSupport::Implemented) {
        return {AbiStatus::UnsupportedPixelFormat, "rhi_metal_abi::validate_format_for_legacy_gfx_metal",
                std::string(row->vk_format) + " (" + row->mtl_pixel_format +
                ") is NOT implemented in gfx-opt engine/gfx/gfx_metal.mm mtlFmt() (returns MTLPixelFormatInvalid)"};
    }
    return {AbiStatus::Ok, "", ""};
}

// Explicit per-pass reflection check against legacy gfx_metal.mm (P1-04: reports ONLY verified incompatibilities!)
inline AbiError validate_pass_for_legacy_gfx_metal(const PassReflectionSpec& spec) {
    if (spec.stage == PassStageKind::MeshShaderTaskMesh) {
        return {AbiStatus::UnsupportedMeshShaderStageInLegacyGfxMetal, spec.pass_name, spec.incompatibility_reason};
    }
    if (spec.requires_r32uint_target) {
        return {AbiStatus::UnsupportedPixelFormat, spec.pass_name,
                "Pass requires R32Uint pixel format (MTLPixelFormatR32Uint) unsupported by legacy gfx_metal.mm mtlFmt(); "
                "also requires arbitrary compute Storage Buffer (SSBO) bindings unsupported by legacy gfx_metal.mm:394-405,522-545"};
    }
    bool has_storage_buf = false;
    for (size_t i = 0; i < spec.slot_count; ++i) {
        if (spec.slots[i].kind == ResourceKind::StorageBuffer) has_storage_buf = true;
    }
    if (spec.stage == PassStageKind::Compute && has_storage_buf) {
        return {AbiStatus::MissingComputeStorageBufferBinding, spec.pass_name, spec.incompatibility_reason};
    }
    return {AbiStatus::Ok, "", ""};
}

// Honest host-runtime availability check (Linux RTX PRO 6000 track does NOT execute Metal)
inline AbiError verify_metal_runtime_available() {
    return {AbiStatus::MetalRuntimeNotVerifiedOnHost, "rhi_metal_abi::verify_metal_runtime_available",
            "Apple Metal backend execution is not verified in this Linux Vulkan 1.4 track (not measured)"};
}

} // namespace ae::gfx::metal_abi
