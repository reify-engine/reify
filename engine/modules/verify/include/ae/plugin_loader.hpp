#pragma once
// include/ae/plugin_loader.hpp — Native ABI v3 Plugin Loader (with lossless V2->V3 & V1->V3 up-adapters).
// Guarantees:
//   1. First-class native execution of `ae_game_v3_entry` (zero state envelope, zero V2->V1 downgrade).
//   2. Lossless V2->V3 up-adapter for `ae_game_v2_entry` and `ae_rules_get` (64-bit coords, 1,000+ entities).
//   3. Lossless V1->V3 up-adapter for legacy `ae_game_v1_entry` test plugins.
//   4. Hard-error enforcement on N-event truncation (never silent drop), paused command queue fallback,
//      atomic staging save/load/migrate (0-byte mutation on failure), and explicit AE_RENDER_SOURCE_UNOBSERVED
//      when no real renderer is attached (never fakes Depth=1.0 / ObjectID=1).

#include "ae/abi.h"
#include "ae/abi_v2.h"
#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/syslimits.h>
#endif
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace ae {

inline std::string hexU64(uint64_t v) {
    std::ostringstream os;
    os << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return os.str();
}

enum class PluginAbiKind : uint8_t {
    None    = 0,
    V1      = 1,
    V2      = 2,
    RulesV1 = 3,
    V3      = 4,
};

inline const char* pluginAbiKindName(PluginAbiKind k) {
    switch (k) {
        case PluginAbiKind::V3:      return "ae_game_v3_entry";
        case PluginAbiKind::V2:      return "ae_game_v2_entry";
        case PluginAbiKind::V1:      return "ae_game_v1_entry";
        case PluginAbiKind::RulesV1: return "ae_rules_get";
        default:                     return "none";
    }
}

inline const char* renderSourceKindName(AeRenderSourceKind k) {
    switch (k) {
        case AE_RENDER_SOURCE_CPU_REF:  return "CPU_REF";
        case AE_RENDER_SOURCE_GPU_REAL: return "GPU_REAL";
        default:                        return "UNOBSERVED";
    }
}

// >=64-byte aligned RAII buffer for opaque plugin state (honors custom power-of-2 state_align >= 64).
class AlignedStateBuffer {
public:
    static constexpr size_t kMinAlignment = 64;

    AlignedStateBuffer() = default;
    explicit AlignedStateBuffer(size_t bytes, size_t alignment = kMinAlignment) {
        resize(bytes, alignment);
    }
    ~AlignedStateBuffer() { clear(); }

    AlignedStateBuffer(const AlignedStateBuffer&) = delete;
    AlignedStateBuffer& operator=(const AlignedStateBuffer&) = delete;

    AlignedStateBuffer(AlignedStateBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), align_(other.align_) {
        other.data_ = nullptr;
        other.size_ = 0;
        other.align_ = kMinAlignment;
    }

    AlignedStateBuffer& operator=(AlignedStateBuffer&& other) noexcept {
        if (this != &other) {
            clear();
            data_ = other.data_;
            size_ = other.size_;
            align_ = other.align_;
            other.data_ = nullptr;
            other.size_ = 0;
            other.align_ = kMinAlignment;
        }
        return *this;
    }

    void resize(size_t bytes, size_t alignment = kMinAlignment) {
        clear();
        if (bytes == 0) return;
        size_t eff_align = std::max(alignment, kMinAlignment);
        if ((eff_align & (eff_align - 1u)) != 0u) {
            throw std::invalid_argument("AlignedStateBuffer: alignment must be power of two");
        }
        size_t alloc_bytes = ((bytes + eff_align - 1u) / eff_align) * eff_align;
        void* p = std::aligned_alloc(eff_align, alloc_bytes);
        if (!p) throw std::bad_alloc();
        std::memset(p, 0, alloc_bytes);
        data_ = static_cast<uint8_t*>(p);
        size_ = bytes;
        align_ = eff_align;
    }

    void zero() {
        if (data_ && size_ > 0) std::memset(data_, 0, size_);
    }

    void clear() {
        if (data_) {
            std::free(data_);
            data_ = nullptr;
            size_ = 0;
        }
    }

    void swap(AlignedStateBuffer& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        std::swap(align_, other.align_);
    }

    uint8_t* data() { return data_; }
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    size_t alignment() const { return align_; }
    bool empty() const { return data_ == nullptr || size_ == 0; }

private:
    uint8_t* data_ = nullptr;
    size_t   size_ = 0;
    size_t   align_ = kMinAlignment;
};

struct HotReloadMetrics {
    double      unload_ms = 0.0;
    double      load_verify_ms = 0.0;
    double      state_restore_ms = 0.0;
    double      total_reload_ms = 0.0;
    bool        state_preserved = false;
    bool        zero_copy_handoff = false;
    bool        schema_migrated = false;
    bool        config_preserved = false;
    bool        data_pack_preserved = false;
    uint32_t    old_schema_version = 0u;
    uint32_t    new_schema_version = 0u;
    std::string staged_path;
};

// Optional plugin symbol invoked after zero-copy same-schema host handoff:
//   extern "C" int ae_game_v3_on_hot_reload(void* state, const uint8_t* cfg, uint32_t cfg_len,
//                                           const uint8_t* dp, uint32_t dp_len);
using AeGameV3OnHotReloadFn = int (*)(void* state,
                                      const uint8_t* config_bytes, uint32_t config_len,
                                      const uint8_t* data_pack_bytes, uint32_t data_pack_len);

// Opaque thread-safe host-owned immutable create_v3 parameter store (preserved across hot-reloads).
struct HostCreateParamsStore;

// Deterministic host-side paused-command queue used when a V3 plugin leaves apply_paused_command == NULL.
struct PausedCommandItem {
    AeInputEventV3       event{};
    std::vector<uint8_t> payload;
};

struct PausedCommandQueue {
    std::vector<PausedCommandItem> pending;
    void clear() { pending.clear(); }
    bool empty() const { return pending.empty(); }
    size_t size() const { return pending.size(); }
};

// Opaque handle for lossless V2->V3 / V1->V3 up-adapter slot (implemented in plugin_bridge.cpp).
struct V3UpAdapterBinding;

class GamePlugin {
public:
    static constexpr uint32_t kMaxStateBytes = 64u * 1024u * 1024u; // 64 MiB sanity bound

    GamePlugin();
    ~GamePlugin();

    GamePlugin(const GamePlugin&) = delete;
    GamePlugin& operator=(const GamePlugin&) = delete;

    GamePlugin(GamePlugin&& other) noexcept;
    GamePlugin& operator=(GamePlugin&& other) noexcept;

    static std::string captureDlErrorSafe() {
#if defined(_WIN32)
        return "win32_loader_error";
#else
        const char* raw = dlerror();
        if (!raw) return "unknown";
        return Json::sanitizeUtf8(std::string(raw));
#endif
    }

    // Load from an already-verified open file descriptor via /proc/self/fd/<fd> (zero TOCTOU on Linux)
    // or F_GETPATH on macOS.
    void loadFromFd(int fd, const std::string& display_label) {
        if (fd < 0) {
            throw std::runtime_error("Invalid file descriptor for plugin: " + display_label);
        }
#if defined(__APPLE__)
        char path_buf[PATH_MAX]{};
        if (::fcntl(fd, F_GETPATH, path_buf) == 0 && path_buf[0] != '\0') {
            loadInternal(std::string(path_buf), display_label);
            return;
        }
        loadInternal(display_label, display_label);
#elif defined(_WIN32)
        loadInternal(display_label, display_label);
#else
        std::string fd_path = "/proc/self/fd/" + std::to_string(fd);
        loadInternal(fd_path, display_label);
#endif
    }

    // Priority: ae_game_v3_entry -> ae_game_v2_entry -> ae_rules_get -> ae_game_v1_entry.
    void load(const std::string& so_path) {
        loadInternal(so_path, so_path);
    }

    void unload();

    HotReloadMetrics hotReload(const std::string& new_so_path, AlignedStateBuffer* state_buf = nullptr);
    HotReloadMetrics hotReload(const std::string& new_so_path, std::vector<uint8_t>* state_buf);

    // Host-owned immutable create_v3 parameters preserved across hotReload() & migrate().
    void setHostCreateParams(uint64_t seed,
                             const uint8_t* config_bytes, uint32_t config_len,
                             const uint8_t* data_pack_bytes, uint32_t data_pack_len) const;
    bool hasHostCreateParams() const;
    uint64_t hostSeed() const;
    std::vector<uint8_t> hostConfigBytes() const;
    std::vector<uint8_t> hostDataPackBytes() const;

    // Content-addressed versioned staging copy (`fork_<sha12>.so`, never overwrites .so in place).
    static std::string stageVersionedPluginPath(const std::string& src_so_path,
                                                const std::string& cache_dir = "",
                                                const std::string& avoid_path = "");

    bool loaded() const { return v3_api_ != nullptr; }
    PluginAbiKind abiKind() const { return abi_kind_; }
    uint32_t abiVersion() const {
        switch (abi_kind_) {
            case PluginAbiKind::V3:      return AE_ABI_VERSION_3;
            case PluginAbiKind::V2:
            case PluginAbiKind::RulesV1: return AE_ABI_VERSION_2;
            case PluginAbiKind::V1:      return AE_ABI_VERSION_1;
            default:                     return 0u;
        }
    }

    size_t stateBytes() const { return v3_api_ ? static_cast<size_t>(v3_api_->state_bytes) : 0u; }
    size_t stateAlign() const { return state_align_; }
    uint32_t stateSchemaVersion() const { return v3_api_ ? v3_api_->state_schema_version : 0u; }

    // Canonical native ABI v3 interface (ALWAYS populated for V3, V2, RulesV1, and V1).
    const AeGameV3* v3Api() const { return v3_api_; }
    const AeGameSpecV3& v3Spec() const { return v3_spec_; }
    const AeGameV2* rawV2Api() const { return raw_v2_api_; }
    const std::string& path() const { return path_; }
    void* lookupSymbol(const char* name) const noexcept;

    uint32_t tickHz() const {
        return clock_info_.tick_hz ? clock_info_.tick_hz : 60u;
    }
    uint32_t sampleHz() const {
        return clock_info_.sample_hz ? clock_info_.sample_hz : 48000u;
    }
    uint64_t samplesPerTick() const {
        return clock_info_.samples_per_tick ? clock_info_.samples_per_tick : 800ULL;
    }

    // Native ABI v3 operations (with strict bounds/truncation checks & atomic staging)
    int createV3(uint64_t seed,
                 const uint8_t* config_bytes, uint32_t config_len,
                 const uint8_t* data_pack_bytes, uint32_t data_pack_len,
                 void* state_buf,
                 uint64_t* out_config_xxh3 = nullptr,
                 uint64_t* out_data_pack_xxh3 = nullptr) const;

    void destroyV3(void* state_buf) const;

    int stepV3(void* state_buf,
               const AeInputEventV3* events, uint32_t event_count,
               const uint8_t* payload_bytes, uint32_t payload_len,
               const AeHostSpeedV3* host_speed,
               AeStepSummaryV3* out_summary,
               AeCommandResultV3* out_cmd_results,
               uint32_t* io_cmd_result_count) const;

    int submitPausedCommand(void* state_buf,
                            const AeInputEventV3& ev,
                            const uint8_t* payload, uint32_t payload_len,
                            PausedCommandQueue& queue,
                            AeCommandResultV3* out_res) const;

    int stepWithPausedQueue(void* state_buf,
                            const AeInputEventV3* events, uint32_t event_count,
                            const uint8_t* payload_bytes, uint32_t payload_len,
                            const AeHostSpeedV3& host_speed,
                            PausedCommandQueue& queue,
                            AeStepSummaryV3* out_summary,
                            std::vector<AeCommandResultV3>& out_cmd_results) const;

    int buildFrameV3(const void* state_buf,
                     const void* prev_state_buf,
                     double alpha,
                     const AeFrameRecorderV3* rec,
                     void* rec_ctx) const;

    int extractEntitiesV3(const void* state_buf,
                          AeEntityObsHeader* out_header,
                          AeEntityObsRecord* out_records,
                          uint32_t record_capacity) const;

    int saveStateV3(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) const;

    int loadOrMigrateV3Atomic(void* live_state_buf,
                              uint32_t from_schema_version,
                              const uint8_t* src,
                              uint32_t src_len) const;

    // Truthful CPU-ref frame render: returns AE_RENDER_SOURCE_UNOBSERVED if plugin has no renderer
    // (NEVER fabricates fake Depth=1.0 or ObjectID=1).
    AeRenderSourceKind renderCpuFrameV3(const void* state_buf,
                                        uint32_t width, uint32_t height,
                                        std::vector<uint8_t>& out_rgb,
                                        std::vector<float>* out_depth,
                                        std::vector<uint16_t>* out_ids,
                                        AeRenderTelemetry* out_telemetry) const;

    int probeGeometryV3(const void* state_buf, uint32_t pose_index, AeGeometryProbe* out_probe,
                        bool* out_area_ratios_measured = nullptr,
                        bool* out_probe_supported = nullptr) const;

    // Formats plugin diagnostic message from get_last_error(state_buf) alongside rc.
    std::string formatLastError(int rc, const void* state_buf) const;

    // Strictly for legacy V1 binary pipe output on genuine V1 plugins (returns false for V2/V3).
    bool extractLegacyV1StateFrame(const void* state_buf, AeStateFrame* out_v1_state) const;

private:
    void loadInternal(const std::string& open_path, const std::string& label);

    void*               handle_ = nullptr;
    PluginAbiKind       abi_kind_ = PluginAbiKind::None;
    size_t              state_align_ = AlignedStateBuffer::kMinAlignment;
    const AeGameV3*              v3_api_ = nullptr;
    AeGameSpecV3                 v3_spec_{};
    ae::core::RationalClockInfo  clock_info_{};
    const AeGameV2*              raw_v2_api_ = nullptr;
    const AeGameV1*     raw_v1_api_ = nullptr;
    std::string         path_;
    std::string         staged_so_path_;
    bool                owns_staged_so_ = false;
    AeGameV3OnHotReloadFn on_hot_reload_fn_ = nullptr;
    V3UpAdapterBinding* up_adapter_ = nullptr;
    mutable std::unique_ptr<HostCreateParamsStore> host_params_;
};

} // namespace ae
