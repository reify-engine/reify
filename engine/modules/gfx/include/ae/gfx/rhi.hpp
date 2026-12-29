#pragma once
// ae::gfx — Zero-virtual-call, deterministic multi-backend RHI (Vulkan 1.4 + Apple Metal 3/4)
// First-class machine-observation channels: frame_sha256, object_id, depth, NaN/Inf GPU atomic counter,
// per-pass GPU timestamp queries, and exact VRAM allocation accounting.

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <type_traits>

namespace ae::gfx {

enum class BackendKind : uint8_t {
    Vulkan14 = 0,
    Metal    = 1,
};

enum class Format : uint8_t {
    Undefined = 0,
    R8Unorm,
    RG8Unorm,
    RGBA8Unorm,
    RGBA8Srgb,
    R16Float,
    RG16Float,
    RGBA16Float,
    RG11B10Float,
    R32Float,
    R32Uint,
    RG32Uint,
    RGBA32Float,
    D32Float,
    D16Unorm,
    BC7Unorm,
    BC7Srgb,
};

enum class MemoryHint : uint8_t {
    DeviceLocal = 0, // Vulkan DEVICE_LOCAL | Metal MTLStorageModePrivate
    HostShared  = 1, // Vulkan HOST_VISIBLE|COHERENT (ReBAR/staging) | Metal MTLStorageModeShared (CopyPass=0)
    Memoryless  = 2, // Vulkan LAZILY_ALLOCATED / transient | Metal MTLStorageModeMemoryless (TBDR tile-only, 0 DRAM)
    Readback    = 3, // Vulkan HOST_VISIBLE|CACHED | Metal MTLStorageModeShared
};

enum class BufferUsage : uint32_t {
    None         = 0,
    Vertex       = 1u << 0,
    Index        = 1u << 1,
    Uniform      = 1u << 2,
    Storage      = 1u << 3,
    Indirect     = 1u << 4,
    TransferSrc  = 1u << 5,
    TransferDst  = 1u << 6,
    DeviceAddr   = 1u << 7,
};

inline constexpr BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline constexpr bool has_usage(BufferUsage a, BufferUsage b) {
    return (static_cast<uint32_t>(a) & static_cast<uint32_t>(b)) != 0;
}

enum class TextureUsage : uint32_t {
    None         = 0,
    Sampled      = 1u << 0,
    Storage      = 1u << 1,
    ColorTarget  = 1u << 2,
    DepthTarget  = 1u << 3,
    TransferSrc  = 1u << 4,
    TransferDst  = 1u << 5,
};

inline constexpr TextureUsage operator|(TextureUsage a, TextureUsage b) {
    return static_cast<TextureUsage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline constexpr bool has_usage(TextureUsage a, TextureUsage b) {
    return (static_cast<uint32_t>(a) & static_cast<uint32_t>(b)) != 0;
}

struct BufferHandle  { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct TextureHandle { uint32_t id = 0; explicit operator bool() const { return id != 0; } };
struct PipeHandle    { uint32_t id = 0; explicit operator bool() const { return id != 0; } };

struct BufferDesc {
    const char* name = "";
    uint64_t    size = 0;
    BufferUsage usage = BufferUsage::Storage;
    MemoryHint  memory = MemoryHint::DeviceLocal;
};

struct TextureDesc {
    const char*  name = "";
    Format       format = Format::RGBA8Unorm;
    uint32_t     width = 1;
    uint32_t     height = 1;
    uint32_t     mip_levels = 1;
    uint32_t     samples = 1;
    TextureUsage usage = TextureUsage::Sampled;
    MemoryHint   memory = MemoryHint::DeviceLocal;
};

struct PassTiming {
    std::string name;
    double      gpu_ms = 0.0;
};

struct VramBreakdown {
    uint64_t geometry_bytes   = 0;
    uint64_t targets_bytes    = 0;
    uint64_t hiz_bytes        = 0;
    uint64_t staging_bytes    = 0;
    uint64_t misc_bytes       = 0;
    uint64_t total_bytes      = 0;
    uint32_t memoryless_count = 0; // Active MTLStorageModeMemoryless / transient attachments
};

struct DeviceCapabilities {
    std::string device_name;
    std::string backend_name;
    uint32_t    api_major = 0;
    uint32_t    api_minor = 0;
    uint32_t    api_patch = 0;
    bool        mesh_shaders = false;
    bool        subgroup_ballot = false;
    bool        subgroup_arithmetic = false;
    bool        subgroup_size_control = false;
    bool        task_supports_required_subgroup_32 = false;
    uint32_t    subgroup_size = 0;
    uint32_t    min_subgroup_size = 0;
    uint32_t    max_subgroup_size = 0;
    uint32_t    max_lights_per_tile = 128;
    bool        memoryless_targets = false;
    bool        unified_memory = false;
    uint32_t    max_mesh_output_vertices = 0;
    uint32_t    max_mesh_output_primitives = 0;
    uint32_t    max_task_workgroup_invocations = 0;
    float       timestamp_period_ns = 1.0f;
};

// First-class deterministic observation snapshot readable by headless verifiers & tests.
struct ObservationFrame {
    uint32_t    width = 0;
    uint32_t    height = 0;
    std::string frame_sha256;       // SHA-256 of final RGBA8 framebuffer
    std::string visbuf_sha256;      // SHA-256 of R32_UINT visibility buffer (empty if non-visbuf)
    std::string object_id_sha256;   // SHA-256 of R32_UINT per-pixel object_id buffer
    std::string depth_sha256;       // SHA-256 of D32_SFLOAT depth buffer
    uint32_t    nan_inf_count = 0;  // GPU atomic counter of NaN/Inf shaded pixels (must be 0)
    uint32_t    unique_objects = 0; // Distinct visible instance IDs in object_id buffer
    float       depth_min = 0.0f;   // Reversed-Z min (0 = far)
    float       depth_max = 0.0f;   // Reversed-Z max (1 = near)
    double      coverage_pct = 0.0; // Non-background pixel percentage
    std::vector<PassTiming> passes;
    double      total_gpu_ms = 0.0;
    VramBreakdown vram{};
};

// Zero-virtual-call static-polymorphic RHI facade (CRTP / direct inline delegation).
// Compiles down to direct backend calls with 0 vtable indirection on both Vulkan 1.4 and Metal.
template <typename Backend>
class Device final {
public:
    template <typename... Args>
    explicit Device(Args&&... args) : impl_(std::forward<Args>(args)...) {}

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] const DeviceCapabilities& caps() const noexcept { return impl_.caps(); }
    [[nodiscard]] VramBreakdown vram_breakdown() const noexcept   { return impl_.vram_breakdown(); }
    [[nodiscard]] Backend& native() noexcept                      { return impl_; }
    [[nodiscard]] const Backend& native() const noexcept          { return impl_; }

    BufferHandle  create_buffer(const BufferDesc& d)   { return impl_.create_buffer(d); }
    TextureHandle create_texture(const TextureDesc& d) { return impl_.create_texture(d); }
    void          destroy_buffer(BufferHandle h)       { impl_.destroy_buffer(h); }
    void          destroy_texture(TextureHandle h)     { impl_.destroy_texture(h); }

    void upload_buffer(BufferHandle h, const void* data, uint64_t bytes) {
        impl_.upload_buffer(h, data, bytes);
    }
    void wait_idle() { impl_.wait_idle(); }

private:
    Backend impl_;
};

// Compile-time contract verification: zero virtual methods in Device<Backend>.
template <typename Backend>
inline constexpr bool kZeroVirtualOverhead = !std::is_polymorphic_v<Device<Backend>>;

} // namespace ae::gfx
