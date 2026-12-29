#pragma once
// AeRulesToV2Adapter (P0-02):
// Wraps any unmodified main `engine/session/rules.h` (`ae_rules_get`) C plugin into the
// unified ABI v2 contract (`AeGameV2`) with:
//   - Zero modification to `engine/session/rules.h` or existing rule plugins
//   - Safe dlerror() string capture before dlclose() (fixes E5 use-after-dlclose bug)
//   - Independent per-adapter callback slots with generation-checked state ownership
//   - Strict typed JSON describe() validation and deterministic seed setup delivery
//   - 64-byte aligned state allocation via ae_v2_alloc_state
//   - Explicit LE snapshot framing & atomic rollback preservation on snapshot_load failure
//   - Honest unsupported status for extract_entities (legacy ae_rules ABI 1 has no entity schema)
//
// This header also provides the standalone explicit-LE codec for variable N-entity observations
// (`serialize_entity_obs_le` / `deserialize_entity_obs_le`) used by native ABI v2/v3 games.

#include "ae/abi_v2.h"
#include "ae/core/types.hpp"

#include <string>
#include <vector>

namespace ae::abi {

// Explicit Little-Endian roundtrip serializer/deserializer for AeEntityObsHeader + AeEntityObsRecord[N]
// with full 64-byte header + payload XXH3-64 integrity verification (P0-02).
[[nodiscard]] bool serialize_entity_obs_le(const AeEntityObsHeader& hdr,
                                           const AeEntityObsRecord* records,
                                           std::vector<core::u8>& out_bytes) noexcept;

[[nodiscard]] bool deserialize_entity_obs_le(const core::u8* data, core::usize size,
                                             AeEntityObsHeader& out_hdr,
                                             std::vector<AeEntityObsRecord>& out_records) noexcept;

[[nodiscard]] inline bool encodeEntityObservation(const AeEntityObsHeader& hdr,
                                                  const AeEntityObsRecord* records,
                                                  std::vector<core::u8>& out_bytes) noexcept {
    return serialize_entity_obs_le(hdr, records, out_bytes);
}

[[nodiscard]] inline bool decodeEntityObservation(const core::u8* data, core::usize size,
                                                  AeEntityObsHeader& out_hdr,
                                                  std::vector<AeEntityObsRecord>& out_records) noexcept {
    return deserialize_entity_obs_le(data, size, out_hdr, out_records);
}

// Adapter wrapping an unmodified `ae_rules_get` dynamic library (.so / .dylib) into AeGameV2.
class AeRulesToV2Adapter {
public:
    AeRulesToV2Adapter() noexcept = default;
    ~AeRulesToV2Adapter() noexcept;

    AeRulesToV2Adapter(const AeRulesToV2Adapter&) = delete;
    AeRulesToV2Adapter& operator=(const AeRulesToV2Adapter&) = delete;

    // Loads a rules .so exporting `ae_rules_get` (ABI 1), parses describe(), and binds an AeGameV2 table.
    [[nodiscard]] bool load_shared_library(const std::string& so_path, std::string& out_error) noexcept;
    void unload() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept { return dl_handle_ != nullptr; }
    [[nodiscard]] const AeGameV2* v2_table() const noexcept;
    [[nodiscard]] const std::string& rules_name() const noexcept { return name_; }
    [[nodiscard]] const std::string& rules_version() const noexcept { return version_; }
    [[nodiscard]] core::i32 tick_ms() const noexcept { return static_cast<core::i32>(tick_ms_); }

private:
    void*       dl_handle_       = nullptr;
    int         slot_index_      = -1;
    core::u64   slot_generation_ = 0u;
    std::string name_{};
    std::string version_{};
    std::string describe_json_{};
    core::i64   tick_ms_         = 0;
    AeGameV2    vtable_{};
};

} // namespace ae::abi
