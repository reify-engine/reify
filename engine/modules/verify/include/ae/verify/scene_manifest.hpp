#pragma once
// ae/verify/scene_manifest.hpp — Declarative `reify.scene_manifest/1` asset binding schema & strict validator.
// Pure CPU (zero Vulkan/GPU dependency); maps ABI v3 mesh/material/UI integer IDs to real GLB/KTX2/PNG/TTF assets.

#include "ae/json.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::verify {

inline constexpr const char* kSceneManifestSchemaId   = "reify.scene_manifest/1";
inline constexpr uint32_t    kSceneManifestInvalidId  = 0xFFFFFFFFu;
inline constexpr uint32_t    kSceneManifestMaxTex     = 4096u;
inline constexpr uint32_t    kMaxExplicitTextures     = kSceneManifestMaxTex;
inline constexpr uint32_t    kSceneManifestMaxMat     = 512u;
inline constexpr uint32_t    kSceneManifestMaxUiSlots = 16u;

struct SceneManifestTexture {
    uint32_t    id   = 0u;
    std::string name;
    std::string path;          // Original path as written in manifest
    std::string resolved_path; // Resolved against manifest parent directory
    bool        srgb = true;
};

struct SceneManifestMaterial {
    uint32_t             id                 = 0u;
    std::string          name;
    std::array<float, 4> base_color_factor  = {1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, 3> emissive_factor    = {0.0f, 0.0f, 0.0f};
    float                alpha_cutoff       = 0.5f;
    float                metallic           = 0.0f;
    float                roughness          = 0.5f;
    float                normal_scale       = 1.0f;
    float                occlusion_strength = 1.0f;
    uint32_t             albedo_texture     = kSceneManifestInvalidId;
    uint32_t             normal_texture     = kSceneManifestInvalidId;
    uint32_t             orm_texture        = kSceneManifestInvalidId;
    uint32_t             emissive_texture   = kSceneManifestInvalidId;
    bool                 double_sided       = false;
    bool                 alpha_mask         = false;
    bool                 micro_detail       = false;
    bool                 translucent        = false;
    bool                 water              = false;
    float                detail_scale       = 1.0f;
    float                detail_strength    = 0.0f;
    float                clearcoat          = 0.0f;
};

enum class SceneManifestMeshSource : uint8_t {
    Glb        = 0,
    Procedural = 1,
};

struct SceneManifestMesh {
    uint32_t                id                        = 0u;
    std::string             name;
    SceneManifestMeshSource source                    = SceneManifestMeshSource::Glb;
    // source == Glb
    std::string             path;
    std::string             resolved_path;
    int32_t                 mesh_index                = -1;   // -1 = all drawInstances/meshes
    bool                    import_embedded_materials = true;
    bool                    ground_min_y              = false;
    float                   unit_scale                = 1.0f;
    // source == Glb skinned actor & animation clip binding (C15)
    bool                    skinned                   = false;
    uint32_t                skin_index                = 0u;
    bool                    has_default_clip_index    = false;
    int32_t                 default_clip_index        = -1;
    std::string             default_clip_name;
    float                   clip_fps                  = 60.0f;
    bool                    loop                      = true;
    bool                    has_phase                 = false;
    float                   phase                     = 0.0f;
    // source == Procedural
    std::string             preset;                           // "unit_cube" | "box" | "plane"
    std::array<float, 3>    size                      = {1.0f, 1.0f, 1.0f};
    float                   uv_scale                  = 1.0f;
    // Shared fallback/default material
    uint32_t                default_material_id       = kSceneManifestInvalidId;
};

struct SceneManifestUiTexture {
    uint32_t    slot = 0u;
    std::string name;
    std::string path;
    std::string resolved_path;
};

struct SceneManifestUiCausal {
    uint32_t elem_id        = kSceneManifestInvalidId;
    uint32_t ui_cmd_index   = kSceneManifestInvalidId;
    uint32_t entity_id      = 0u;
    uint64_t cause_event_id = 0u;
    uint64_t cause_tick     = 0u;
};

struct SceneManifestFont {
    std::string path;
    std::string resolved_path;
    uint32_t    atlas_width  = 512u;
    uint32_t    atlas_height = 512u;
    float       em_size_px   = 28.0f;
    float       sdf_px_range = 3.0f;
    uint32_t    gutter_px    = 1u;
};

struct SceneManifestAtmosphere {
    std::array<float, 3> sky_horizon         = {0.0f, 0.0f, 0.0f};
    float                cloud_strength      = 0.0f;
    std::array<float, 3> sky_zenith          = {0.0f, 0.0f, 0.0f};
    float                sun_disc_strength   = 0.0f;
    std::array<float, 3> fog_color           = {0.0f, 0.0f, 0.0f};
    float                fog_density         = 0.0f;
    std::array<float, 3> ambient_ground      = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> ambient_sky         = {0.0f, 0.0f, 0.0f};
    float                exposure            = 1.15f;
    float                sscs_length_m       = 0.38f;
    float                sscs_thickness      = 0.08f;
    float                sscs_strength       = 0.88f;
    std::array<float, 3> csm_splits          = {6.5f, 18.0f, 55.0f};
    float                csm_bias            = 0.0008f;
    float                vol_scattering      = 0.016f;
    float                vol_anisotropy      = 0.62f;
    float                vol_max_dist        = 42.0f;
    float                gi_strength         = 1.0f;
    float                sun_angular_rad     = 0.024f;
    float                water_ior           = 1.333f;
    std::array<float, 3> water_absorption    = {0.42f, 0.14f, 0.07f};
    float                water_wave_scale    = 2.6f;
    float                water_wave_strength = 0.14f;
    float                sharpen_strength    = 0.18f;
};

struct SceneManifest {
    std::string                         schema;
    std::string                         manifest_path;
    std::string                         base_dir;
    std::string                         manifest_sha256;
    std::vector<SceneManifestTexture>   textures;    // sorted by id (0..T-1)
    std::vector<SceneManifestMaterial>  materials;   // sorted by id (0..M-1)
    std::vector<SceneManifestMesh>      meshes;      // sorted by id (0..K-1)
    std::vector<SceneManifestUiTexture> ui_textures; // sorted by slot
    std::vector<SceneManifestUiCausal>  ui_causal;   // optional 2D UI elem/cmd -> (entity_id, cause_event_id) bindings
    bool                                has_font       = false;
    SceneManifestFont                   font{};
    bool                                has_atmosphere = false;
    SceneManifestAtmosphere             atmosphere{};
};

struct SceneManifestLoadResult {
    bool          ok = false;
    std::string   error_code;
    std::string   error_field;
    std::string   error_message;
    SceneManifest manifest;
};

// Parse and strictly validate a `reify.scene_manifest/1` JSON file (1:1 with scene_manifest.schema.json).
SceneManifestLoadResult loadSceneManifestFile(const std::string& path);

// Parse and strictly validate a `reify.scene_manifest/1` Json value with explicit base_dir & precomputed sha256.
SceneManifestLoadResult parseSceneManifestJson(const Json& root,
                                               const std::string& base_dir,
                                               const std::string& manifest_path,
                                               const std::string& manifest_sha256);

// Decode a standard PNG file (via libpng) strictly to RGBA8. Returns false with error message on failure.
bool decodePngFileToRgba8(const std::string& path,
                          std::vector<uint8_t>& out_rgba8,
                          uint32_t& out_w,
                          uint32_t& out_h,
                          std::string& out_error);

} // namespace ae::verify
