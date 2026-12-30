#include "ae/rules_v2_adapter.hpp"
#include "ae/legacy_rules_abi.h"
#include "ae/core/hash.hpp"
#include "ae/core/le_codec.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace ae::abi {

namespace {

constexpr core::i32 kAeRulesAbi1         = AE_RULES_ABI;
constexpr core::i32 kAeInputArgs         = AE_INPUT_ARGS;
constexpr core::i32 kAeAdvanced          = AE_ADVANCED;
constexpr core::i32 kAeEnded             = AE_ENDED;
constexpr core::u64 kRulesStateMagic     = 0x4145525632535441ULL;
constexpr core::u32 kSnapMagicAer1       = 0x41455231u; // Legacy "AER1" (read compat)
constexpr core::u32 kSnapMagicAer2       = 0x41455232u; // "AER2" with seed preservation
constexpr int       kErrUnsupported      = -100;
constexpr size_t    kMaxAdapterSlots     = 32u;
constexpr size_t    kMaxGameIdBytes      = sizeof(AeGameSpecV2{}.game_id) - 1u; // 23
constexpr size_t    kMaxVersionBytes     = sizeof(AeGameSpecV2{}.version) - 1u; // 15
constexpr core::i64 kMaxTickMs           = 60000;

struct DescribeMetadata {
    std::string name;
    std::string version;
    core::i32   tick_ms = 0;
};

// Strict zero-dependency JSON parser for top-level rules.describe() metadata.
class StrictDescribeParser {
public:
    explicit StrictDescribeParser(const std::string& src) noexcept : s_(src) {}

    bool parse(DescribeMetadata& out, std::string& out_error) {
        skipWs();
        if (pos_ >= s_.size() || s_[pos_] != '{') {
            out_error = "rules.describe() must be a JSON object";
            return false;
        }
        ++pos_;
        skipWs();

        bool has_name = false;
        bool has_version = false;
        bool has_tick_ms = false;
        std::string name;
        std::string version;
        core::i64 tick_ms = 0;

        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
        } else {
            while (true) {
                skipWs();
                std::string key;
                if (!parseString(key, out_error)) return false;
                skipWs();
                if (pos_ >= s_.size() || s_[pos_] != ':') {
                    out_error = "Expected ':' after JSON key '" + key + "'";
                    return false;
                }
                ++pos_;
                skipWs();

                if (key == "name") {
                    if (has_name) {
                        out_error = "Duplicate 'name' field in rules.describe()";
                        return false;
                    }
                    if (!parseString(name, out_error)) return false;
                    has_name = true;
                } else if (key == "version") {
                    if (has_version) {
                        out_error = "Duplicate 'version' field in rules.describe()";
                        return false;
                    }
                    if (!parseString(version, out_error)) return false;
                    has_version = true;
                } else if (key == "tickMs") {
                    if (has_tick_ms) {
                        out_error = "Duplicate 'tickMs' field in rules.describe()";
                        return false;
                    }
                    if (!parseStrictInteger(tick_ms, out_error)) return false;
                    has_tick_ms = true;
                } else {
                    if (!skipValue(0, out_error)) return false;
                }

                skipWs();
                if (pos_ >= s_.size()) {
                    out_error = "Unterminated JSON object in rules.describe()";
                    return false;
                }
                if (s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (s_[pos_] == '}') {
                    ++pos_;
                    break;
                }
                out_error = "Expected ',' or '}' in rules.describe()";
                return false;
            }
        }

        skipWs();
        if (pos_ != s_.size()) {
            out_error = "Trailing tokens after JSON object in rules.describe()";
            return false;
        }
        if (!has_name || name.empty()) {
            out_error = "rules.describe() missing non-empty string 'name'";
            return false;
        }
        if (name.size() > kMaxGameIdBytes) {
            out_error = "rules.describe() 'name' exceeds 23-byte ABI v2 game_id limit";
            return false;
        }
        if (!has_version) {
            out_error = "rules.describe() missing string 'version'";
            return false;
        }
        if (version.size() > kMaxVersionBytes) {
            out_error = "rules.describe() 'version' exceeds 15-byte ABI v2 version limit";
            return false;
        }
        if (!has_tick_ms || tick_ms <= 0 || tick_ms > kMaxTickMs) {
            out_error = "rules.describe() missing valid integer 'tickMs' in [1..60000]";
            return false;
        }

        AeRationalClock clk = ae_clock_init_60hz_48khz(0ULL);
        clk.tick_num = static_cast<uint32_t>(tick_ms);
        clk.tick_den = 1000u;
        uint64_t spt = 0u;
        if (!ae_clock_samples_per_tick(&clk, &spt) || spt == 0u) {
            out_error = "rules.describe() 'tickMs' produces invalid audio clock";
            return false;
        }

        out.name    = std::move(name);
        out.version = std::move(version);
        out.tick_ms = static_cast<core::i32>(tick_ms);
        return true;
    }

private:
    void skipWs() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static bool parseHex4(const std::string& s, size_t p, uint32_t& out) noexcept {
        if (p + 4u > s.size()) return false;
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const char c = s[p + i];
            uint32_t d = 0u;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
            v = (v << 4u) | d;
        }
        out = v;
        return true;
    }

    bool parseString(std::string& out, std::string& out_error) {
        out.clear();
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            out_error = "Expected JSON string";
            return false;
        }
        ++pos_;
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                out_error = "Unescaped control character in JSON string";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) {
                out_error = "Unterminated escape in JSON string";
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parseHex4(s_, pos_, cp)) {
                        out_error = "Invalid \\uXXXX escape in JSON string";
                        return false;
                    }
                    pos_ += 4u;
                    if (cp == 0u) {
                        out_error = "Embedded NUL not permitted in rules.describe() strings";
                        return false;
                    }
                    if (cp <= 0x7Fu) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp <= 0x7FFu) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    out_error = "Invalid escape sequence in JSON string";
                    return false;
            }
        }
        out_error = "Unterminated JSON string";
        return false;
    }

    bool parseStrictInteger(core::i64& out, std::string& out_error) {
        if (pos_ >= s_.size()) {
            out_error = "Expected JSON integer";
            return false;
        }
        bool neg = false;
        if (s_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            out_error = "Invalid integer token in rules.describe()";
            return false;
        }
        if (s_[pos_] == '0' && pos_ + 1u < s_.size() && s_[pos_ + 1u] >= '0' && s_[pos_ + 1u] <= '9') {
            out_error = "Leading zeros not permitted in JSON integer";
            return false;
        }
        uint64_t acc = 0u;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
            if (acc > (static_cast<uint64_t>(std::numeric_limits<core::i64>::max()) - d) / 10u) {
                out_error = "Integer overflow in rules.describe()";
                return false;
            }
            acc = acc * 10u + d;
        }
        if (pos_ < s_.size()) {
            const char next = s_[pos_];
            if (next == '.' || next == 'e' || next == 'E') {
                out_error = "Expected strict integer without fractional/exponent part";
                return false;
            }
        }
        out = neg ? -static_cast<core::i64>(acc) : static_cast<core::i64>(acc);
        return true;
    }

    bool skipNumber(std::string& out_error) {
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            out_error = "Invalid JSON number";
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                out_error = "Invalid JSON decimal";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                out_error = "Invalid JSON exponent";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool skipValue(int depth, std::string& out_error) {
        if (depth > 64) {
            out_error = "JSON nesting depth exceeded in rules.describe()";
            return false;
        }
        skipWs();
        if (pos_ >= s_.size()) {
            out_error = "Unexpected end of JSON in rules.describe()";
            return false;
        }
        const char c = s_[pos_];
        if (c == '"') {
            std::string ignored;
            return parseString(ignored, out_error);
        }
        if (c == '{') {
            ++pos_;
            skipWs();
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                skipWs();
                std::string k;
                if (!parseString(k, out_error)) return false;
                skipWs();
                if (pos_ >= s_.size() || s_[pos_] != ':') {
                    out_error = "Expected ':' in nested JSON object";
                    return false;
                }
                ++pos_;
                if (!skipValue(depth + 1, out_error)) return false;
                skipWs();
                if (pos_ >= s_.size()) {
                    out_error = "Unterminated nested JSON object";
                    return false;
                }
                if (s_[pos_] == ',') { ++pos_; continue; }
                if (s_[pos_] == '}') { ++pos_; return true; }
                out_error = "Expected ',' or '}' in nested JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            skipWs();
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skipValue(depth + 1, out_error)) return false;
                skipWs();
                if (pos_ >= s_.size()) {
                    out_error = "Unterminated JSON array";
                    return false;
                }
                if (s_[pos_] == ',') { ++pos_; continue; }
                if (s_[pos_] == ']') { ++pos_; return true; }
                out_error = "Expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == 't' && s_.compare(pos_, 4u, "true") == 0) { pos_ += 4u; return true; }
        if (c == 'f' && s_.compare(pos_, 5u, "false") == 0) { pos_ += 5u; return true; }
        if (c == 'n' && s_.compare(pos_, 4u, "null") == 0) { pos_ += 4u; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return skipNumber(out_error);

        out_error = "Unexpected JSON token in rules.describe()";
        return false;
    }

    const std::string& s_;
    size_t             pos_ = 0u;
};

struct BoundRulesSlot {
    ::ae_rules  rules{};
    std::string name{};
    std::string version{};
    core::i32   tick_ms    = 0;
    core::u64   generation = 0u;
    bool        in_use     = false;
};

std::mutex                                        g_slots_mutex;
std::array<BoundRulesSlot, kMaxAdapterSlots>      g_slots{};

// 64-byte aligned opaque state stored in the caller's ae_v2_alloc_state buffer.
struct alignas(64) RulesV2State {
    core::u64      magic           = kRulesStateMagic;
    core::u64      slot_generation = 0u;
    core::u32      slot_index      = 0u;
    core::u32      _pad0           = 0u;
    core::u64      seed            = 0u;
    core::u64      tick            = 0u;
    core::u64      state_hash      = 0u;
    void*          rules_run       = nullptr;
    core::i32      last_ms         = 0;
    core::i32      last_flags      = 0;
    core::u32      save_len        = 0u;
    core::u32      state_len       = 0u;
    core::u8       save_buf[4096]{};
    core::u8       state_buf[4096]{};
    char           last_err[256]{};
};
static_assert(alignof(RulesV2State) == 64, "RulesV2State must be 64-byte aligned");

void set_err(RulesV2State* st, const char* msg, core::usize len) noexcept {
    if (!st) return;
    const core::usize n = len < sizeof(st->last_err) - 1u ? len : sizeof(st->last_err) - 1u;
    if (n > 0u && msg) std::memcpy(st->last_err, msg, n);
    st->last_err[n] = '\0';
}

void set_err_cstr(RulesV2State* st, const char* msg) noexcept {
    if (!st || !msg) return;
    set_err(st, msg, std::strlen(msg));
}

[[nodiscard]] bool validate_step_spans(const ::ae_step& step,
                                       size_t max_save_bytes,
                                       size_t max_state_bytes) noexcept {
    if (step.save.size < 0) return false;
    if (step.save.size > 0 && !step.save.data) return false;
    if (static_cast<uint64_t>(step.save.size) > static_cast<uint64_t>(max_save_bytes)) return false;

    if (step.state.size < 0) return false;
    if (step.state.size > 0 && !step.state.data) return false;
    if (static_cast<uint64_t>(step.state.size) > static_cast<uint64_t>(max_state_bytes)) return false;
    return true;
}

[[nodiscard]] bool capture_step_checked(RulesV2State* st, const ::ae_step& step, core::u64 next_tick) noexcept {
    if (!st) return false;
    if (!validate_step_spans(step, sizeof(st->save_buf), sizeof(st->state_buf))) {
        set_err_cstr(st, "rules step produced invalid or >4096-byte save/state span");
        return false;
    }

    st->tick       = next_tick;
    st->last_ms    = step.ms;
    st->last_flags = step.flags;
    st->save_len   = static_cast<core::u32>(step.save.size);
    if (st->save_len > 0u) {
        std::memcpy(st->save_buf, step.save.data, st->save_len);
    }
    st->state_len = static_cast<core::u32>(step.state.size);
    if (st->state_len > 0u) {
        std::memcpy(st->state_buf, step.state.data, st->state_len);
    }
    st->state_hash = core::xxh3_64(st->save_buf, st->save_len, st->tick);
    return true;
}

std::string build_seed_setup_json(uint64_t seed) {
    return std::string("{\"seed\":") + std::to_string(seed) + "}";
}

bool acquire_slot_rules(size_t slot_idx, const RulesV2State* st, ::ae_rules& out_rules) noexcept {
    if (!st || st->magic != kRulesStateMagic || st->slot_index != slot_idx) return false;
    std::lock_guard<std::mutex> lk(g_slots_mutex);
    const BoundRulesSlot& sl = g_slots[slot_idx];
    if (!sl.in_use || sl.generation != st->slot_generation) return false;
    out_rules = sl.rules;
    return true;
}

template <size_t Slot>
struct SlotDispatch {
    static void cb_get_spec(AeGameSpecV2* out_spec) {
        if (!out_spec) return;
        std::memset(out_spec, 0, sizeof(*out_spec));

        std::string name;
        std::string version;
        core::i32 tick_ms = 0;
        {
            std::lock_guard<std::mutex> lk(g_slots_mutex);
            const BoundRulesSlot& sl = g_slots[Slot];
            if (!sl.in_use) return;
            name    = sl.name;
            version = sl.version;
            tick_ms = sl.tick_ms;
        }

        out_spec->abi_version       = AE_ABI_VERSION_2;
        out_spec->struct_size       = sizeof(AeGameSpecV2);
        out_spec->layout_hash       = ae_abi_v2_compute_layout_hash();
        out_spec->default_seed      = 1ULL;
        out_spec->state_bytes       = sizeof(RulesV2State);
        out_spec->state_align       = alignof(RulesV2State);
        out_spec->max_entities      = 1024u;
        out_spec->max_hud_slots     = 6u;
        out_spec->render_width      = 1280u;
        out_spec->render_height     = 720u;
        out_spec->l3_required_cells = 0u;
        out_spec->hash_algorithm    = AE_HASH_ALGO_XXH3_64;
        out_spec->endianness        = AE_ENDIAN_LITTLE;
        out_spec->coords            = ae_coord_contract_default();
        out_spec->clock             = ae_clock_init_60hz_48khz(0ULL);
        out_spec->clock.tick_num    = static_cast<core::u32>(tick_ms);
        out_spec->clock.tick_den    = 1000u;
        std::memcpy(out_spec->game_id, name.data(), name.size());
        out_spec->game_id[name.size()] = '\0';
        std::memcpy(out_spec->version, version.data(), version.size());
        out_spec->version[version.size()] = '\0';
    }

    static int cb_create(uint64_t seed, void* state_buf, uint32_t state_bytes, uint32_t state_align) {
        if (!state_buf) return -1;
        if (state_bytes < sizeof(RulesV2State) || state_align < alignof(RulesV2State)) return -2;
        if ((reinterpret_cast<uintptr_t>(state_buf) % alignof(RulesV2State)) != 0u) return -3;

        ::ae_rules rules{};
        core::u64 gen = 0u;
        {
            std::lock_guard<std::mutex> lk(g_slots_mutex);
            const BoundRulesSlot& sl = g_slots[Slot];
            if (!sl.in_use) return -1;
            rules = sl.rules;
            gen   = sl.generation;
        }

        auto* st = static_cast<RulesV2State*>(state_buf);
        *st = RulesV2State{};
        st->magic           = kRulesStateMagic;
        st->slot_index      = static_cast<core::u32>(Slot);
        st->slot_generation = gen;
        st->seed            = seed;
        st->tick            = 0u;

        const std::string setup_json = build_seed_setup_json(seed);
        const ::ae_bytes setup{reinterpret_cast<const uint8_t*>(setup_json.data()),
                               static_cast<core::i64>(setup_json.size())};
        const ::ae_bytes empty{nullptr, 0};
        ::ae_step out{};
        st->rules_run = rules.open(setup, empty, &out);
        if (!st->rules_run) {
            set_err(st, reinterpret_cast<const char*>(out.error.data),
                    out.error.size > 0 ? static_cast<core::usize>(out.error.size) : 0u);
            return -4;
        }
        if (!capture_step_checked(st, out, 0u)) {
            if (rules.close) rules.close(st->rules_run);
            st->rules_run = nullptr;
            return -5;
        }
        return 0;
    }

    static void cb_destroy(void* state_buf) {
        if (!state_buf) return;
        auto* st = static_cast<RulesV2State*>(state_buf);
        ::ae_rules rules{};
        if (!acquire_slot_rules(Slot, st, rules)) return;
        if (st->rules_run && rules.close) {
            rules.close(st->rules_run);
            st->rules_run = nullptr;
        }
        st->magic = 0u;
    }

    static int cb_step(void* state_buf, const AeInputFrameV2* inputs, uint32_t input_count,
                       AeStepSummaryV2* out_summary) {
        if (!state_buf) return -1;
        if (input_count > 0u && !inputs) return -3;
        if (input_count > static_cast<uint32_t>(std::numeric_limits<core::i32>::max())) return -3;

        auto* st = static_cast<RulesV2State*>(state_buf);
        ::ae_rules rules{};
        if (!acquire_slot_rules(Slot, st, rules)) return -1;
        if (!st->rules_run) return -2;

        std::vector<::ae_input> raw(input_count);
        for (uint32_t i = 0u; i < input_count; ++i) {
            raw[i].code = inputs[i].code;
            for (int a = 0; a < kAeInputArgs; ++a) raw[i].args[a] = inputs[i].args[a];
        }

        ::ae_step out{};
        const core::i32 rc = rules.step(
            st->rules_run,
            input_count == 0u ? nullptr : raw.data(),
            static_cast<core::i32>(input_count),
            &out);
        if (rc != 0) {
            set_err(st, reinterpret_cast<const char*>(out.error.data),
                    out.error.size > 0 ? static_cast<core::usize>(out.error.size) : 0u);
            return rc;
        }

        if (!capture_step_checked(st, out, st->tick + 1ULL)) {
            return -5;
        }

        if (out_summary) {
            std::memset(out_summary, 0, sizeof(*out_summary));
            out_summary->tick          = st->tick;
            out_summary->state_hash_64 = st->state_hash;
            out_summary->phase         = (st->last_flags & kAeEnded) ? AE_V2_PHASE_ENDED
                                       : ((st->last_flags & kAeAdvanced) ? AE_V2_PHASE_RUNNING : AE_V2_PHASE_PAUSED);
            out_summary->entity_count  = 0u;
            out_summary->elapsed_ms    = st->last_ms;
        }
        return 0;
    }

    static int cb_extract_entities(const void* state_buf, AeEntityObsHeader* out_header,
                                   AeEntityObsRecord* /*out_records*/, uint32_t /*record_capacity*/) {
        if (out_header) std::memset(out_header, 0, sizeof(*out_header));
        if (!state_buf || !out_header) return -1;
        const auto* st = static_cast<const RulesV2State*>(state_buf);
        ::ae_rules rules{};
        if (!acquire_slot_rules(Slot, st, rules)) return -1;
        // Legacy ae_rules ABI 1 exposes opaque bytes without a structured entity observation schema.
        return kErrUnsupported;
    }

    static int cb_snapshot_save(const void* state_buf, void* dst, uint32_t* io_bytes) {
        if (!state_buf || !io_bytes) return -1;
        const auto* st = static_cast<const RulesV2State*>(state_buf);
        ::ae_rules rules{};
        if (!acquire_slot_rules(Slot, st, rules)) return -1;
        if (st->save_len > sizeof(st->save_buf)) return -3;

        std::vector<core::u8> buf;
        buf.reserve(36u + st->save_len);
        core::LeWriter w(buf);
        w.write_u32(kSnapMagicAer2);
        w.write_u32(2u);
        w.write_u64(st->seed);
        w.write_u64(st->tick);
        w.write_u32(st->save_len);
        w.write_u64(core::xxh3_64(st->save_buf, st->save_len, st->tick ^ st->seed));
        w.write_bytes(st->save_buf, st->save_len);

        if (!dst || *io_bytes < buf.size()) {
            *io_bytes = static_cast<uint32_t>(buf.size());
            return -2;
        }
        std::memcpy(dst, buf.data(), buf.size());
        *io_bytes = static_cast<uint32_t>(buf.size());
        return 0;
    }

    static int cb_snapshot_load(void* state_buf, const void* src, uint32_t bytes) {
        if (!state_buf || !src || bytes < 28u) return -1;
        auto* st = static_cast<RulesV2State*>(state_buf);
        ::ae_rules rules{};
        if (!acquire_slot_rules(Slot, st, rules)) return -1;

        core::LeReader r(static_cast<const core::u8*>(src), bytes);
        core::u32 magic = 0u, ver = 0u, slen = 0u;
        core::u64 sseed = st->seed, stick = 0u, shash = 0u;
        if (!r.read_u32(magic) || !r.read_u32(ver)) return -2;

        core::u64 expected_hash_seed = 0u;
        if (magic == kSnapMagicAer2 && ver == 2u) {
            if (!r.read_u64(sseed) || !r.read_u64(stick) || !r.read_u32(slen) || !r.read_u64(shash)) {
                return -2;
            }
            expected_hash_seed = stick ^ sseed;
        } else if (magic == kSnapMagicAer1 && ver == 1u) {
            if (!r.read_u64(stick) || !r.read_u32(slen) || !r.read_u64(shash)) {
                return -2;
            }
            expected_hash_seed = stick;
        } else {
            return -3;
        }

        if (slen > sizeof(st->save_buf) || r.remaining() != slen) {
            return -3;
        }

        std::vector<core::u8> payload(slen);
        if (!r.read_bytes(payload.data(), slen) || !r.eof()) return -4;
        if (core::xxh3_64(payload.data(), payload.size(), expected_hash_seed) != shash) return -5;

        // Atomic replacement: open and validate new instance FIRST; only close old instance on full success!
        const std::string setup_json = build_seed_setup_json(sseed);
        const ::ae_bytes setup{reinterpret_cast<const uint8_t*>(setup_json.data()),
                               static_cast<core::i64>(setup_json.size())};
        const ::ae_bytes save_b{payload.empty() ? nullptr : payload.data(),
                                static_cast<core::i64>(payload.size())};
        ::ae_step out{};
        void* new_run = rules.open(setup, save_b, &out);
        if (!new_run) {
            set_err(st, reinterpret_cast<const char*>(out.error.data),
                    out.error.size > 0 ? static_cast<core::usize>(out.error.size) : 0u);
            return -6;
        }
        if (!validate_step_spans(out, sizeof(st->save_buf), sizeof(st->state_buf))) {
            if (rules.close) rules.close(new_run);
            set_err_cstr(st, "snapshot_load produced invalid or >4096-byte save/state span");
            return -7;
        }

        if (st->rules_run && rules.close) {
            rules.close(st->rules_run);
        }
        st->rules_run = new_run;
        st->seed      = sseed;
        (void)capture_step_checked(st, out, stick);
        return 0;
    }

    static const char* cb_get_last_error(const void* state_buf) {
        if (!state_buf) return "";
        const auto* st = static_cast<const RulesV2State*>(state_buf);
        if (st->magic != kRulesStateMagic) return "";
        return st->last_err;
    }

    static void bind(AeGameV2& vtable) noexcept {
        vtable.get_spec         = cb_get_spec;
        vtable.create           = cb_create;
        vtable.destroy          = cb_destroy;
        vtable.step             = cb_step;
        vtable.extract_entities = cb_extract_entities;
        vtable.snapshot_save    = cb_snapshot_save;
        vtable.snapshot_load    = cb_snapshot_load;
        vtable.get_last_error   = cb_get_last_error;
    }
};

using BindFn = void (*)(AeGameV2&) noexcept;

template <size_t... Is>
constexpr std::array<BindFn, sizeof...(Is)> make_binders(std::index_sequence<Is...>) noexcept {
    return { &SlotDispatch<Is>::bind... };
}

void bind_slot_vtable(size_t slot, AeGameV2& vtable) noexcept {
    static constexpr auto kBinders = make_binders(std::make_index_sequence<kMaxAdapterSlots>{});
    kBinders[slot](vtable);
}

constexpr core::u64 kEntityObsDigestSeed = 0x4145454F5632ULL;

[[nodiscard]] bool validate_entity_obs_header_fields(const AeEntityObsHeader& hdr) noexcept {
    if (hdr.magic != AE_ENTITY_OBS_MAGIC) return false;
    if (hdr.version != AE_ENTITY_OBS_VERSION) return false;
    if (hdr.record_stride != sizeof(AeEntityObsRecord)) return false;
    if (hdr.entity_count > hdr.entity_capacity) return false;
    if (hdr.coord_handedness != AE_HANDEDNESS_RIGHT) return false;
    if (!ae_axes_are_orthogonal(hdr.coord_up_axis, hdr.coord_cam_fwd)) return false;
    constexpr core::u64 kMaxEntities =
        (UINT64_MAX - static_cast<core::u64>(sizeof(AeEntityObsHeader))) / sizeof(AeEntityObsRecord);
    if (static_cast<core::u64>(hdr.entity_count) > kMaxEntities) return false;
    return true;
}

} // namespace

bool serialize_entity_obs_le(const AeEntityObsHeader& hdr,
                             const AeEntityObsRecord* records,
                             std::vector<core::u8>& out_bytes) noexcept {
    if (!validate_entity_obs_header_fields(hdr)) return false;
    if (hdr.entity_count > 0u && !records) return false;

    const core::u64 payload_bytes =
        static_cast<core::u64>(hdr.entity_count) * static_cast<core::u64>(sizeof(AeEntityObsRecord));
    const core::u64 total_len = sizeof(AeEntityObsHeader) + payload_bytes;

    out_bytes.clear();
    out_bytes.reserve(static_cast<core::usize>(total_len));
    core::LeWriter w(out_bytes);
    // Write 64-byte header with frame_digest_xxh3 masked to 0 first
    w.write_u32(hdr.magic);
    w.write_u32(hdr.version);
    w.write_u32(hdr.record_stride);
    w.write_u32(hdr.entity_count);
    w.write_u32(hdr.entity_capacity);
    w.write_u32(hdr.coord_handedness);
    w.write_u32(hdr.coord_up_axis);
    w.write_u32(hdr.coord_cam_fwd);
    w.write_u64(hdr.tick);
    w.write_u64(total_len);
    w.write_u64(0ULL); // offset 48..55: masked to 0 for complete header+payload XXH3-64
    w.write_u64(hdr.state_hash_64);

    for (uint32_t i = 0; i < hdr.entity_count; ++i) {
        const AeEntityObsRecord& rec = records[i];
        w.write_u32(rec.entity_id);
        w.write_u32(rec.generation);
        w.write_u32(rec.flags);
        w.write_u16(rec.group_id);
        w.write_u16(rec.state_code);
        for (int k = 0; k < 3; ++k) w.write_i64(rec.pos_um[k]);
        for (int k = 0; k < 4; ++k) w.write_f32(rec.rot_xyzw[k]);
        for (int k = 0; k < 3; ++k) w.write_i32(rec.vel_mm_s[k]);
        w.write_i32(rec.health);
        w.write_i32(rec.max_health);
        w.write_u32(rec.status_bits);
    }

    if (out_bytes.size() != static_cast<core::usize>(total_len)) return false;

    const core::u64 frame_digest = core::xxh3_64(out_bytes.data(), out_bytes.size(), kEntityObsDigestSeed);
    for (size_t b = 0; b < 8u; ++b) {
        out_bytes[offsetof(AeEntityObsHeader, frame_digest_xxh3) + b] =
            static_cast<core::u8>((frame_digest >> (b * 8u)) & 0xFFu);
    }
    return true;
}

bool deserialize_entity_obs_le(const core::u8* data, core::usize size,
                               AeEntityObsHeader& out_hdr,
                               std::vector<AeEntityObsRecord>& out_records) noexcept {
    if (!data || size < sizeof(AeEntityObsHeader)) return false;

    core::LeReader r(data, size);
    AeEntityObsHeader h{};
    if (!r.read_u32(h.magic) || !r.read_u32(h.version) ||
        !r.read_u32(h.record_stride) || !r.read_u32(h.entity_count) ||
        !r.read_u32(h.entity_capacity) || !r.read_u32(h.coord_handedness) ||
        !r.read_u32(h.coord_up_axis) || !r.read_u32(h.coord_cam_fwd) ||
        !r.read_u64(h.tick) || !r.read_u64(h.total_byte_len) ||
        !r.read_u64(h.frame_digest_xxh3) || !r.read_u64(h.state_hash_64)) {
        return false;
    }

    if (!validate_entity_obs_header_fields(h)) return false;
    if (h.total_byte_len != static_cast<core::u64>(size)) return false;

    const core::usize payload_len = size - sizeof(AeEntityObsHeader);
    if (payload_len != static_cast<core::usize>(h.entity_count) * sizeof(AeEntityObsRecord)) return false;

    // Verify full-frame XXH3-64 covering ALL 64 header bytes (with digest slot zeroed) + ALL payload bytes.
    std::vector<core::u8> masked(data, data + size);
    std::memset(masked.data() + offsetof(AeEntityObsHeader, frame_digest_xxh3), 0, sizeof(uint64_t));
    const core::u64 expected_digest = core::xxh3_64(masked.data(), masked.size(), kEntityObsDigestSeed);
    if (expected_digest != h.frame_digest_xxh3) return false;

    std::vector<AeEntityObsRecord> recs(h.entity_count);
    for (uint32_t i = 0; i < h.entity_count; ++i) {
        AeEntityObsRecord& rec = recs[i];
        if (!r.read_u32(rec.entity_id) || !r.read_u32(rec.generation) ||
            !r.read_u32(rec.flags) || !r.read_u16(rec.group_id) || !r.read_u16(rec.state_code)) {
            return false;
        }
        for (int k = 0; k < 3; ++k) if (!r.read_i64(rec.pos_um[k])) return false;
        for (int k = 0; k < 4; ++k) if (!r.read_f32(rec.rot_xyzw[k])) return false;
        for (int k = 0; k < 3; ++k) if (!r.read_i32(rec.vel_mm_s[k])) return false;
        if (!r.read_i32(rec.health) || !r.read_i32(rec.max_health) || !r.read_u32(rec.status_bits)) {
            return false;
        }
    }
    if (!r.eof()) return false;

    out_hdr     = h;
    out_records = std::move(recs);
    return true;
}

AeRulesToV2Adapter::~AeRulesToV2Adapter() noexcept {
    unload();
}

bool AeRulesToV2Adapter::load_shared_library(const std::string& so_path, std::string& out_error) noexcept {
    unload();
    out_error.clear();

#if defined(_WIN32)
    auto close_lib = [](void* lib) noexcept {
        if (lib) ::FreeLibrary(static_cast<HMODULE>(lib));
    };
    void* h = static_cast<void*>(::LoadLibraryA(so_path.c_str()));
    if (!h) {
        out_error = "LoadLibraryA failed (code=" + std::to_string(::GetLastError()) + ")";
        return false;
    }
    FARPROC raw_sym = ::GetProcAddress(static_cast<HMODULE>(h), "ae_rules_get");
    if (!raw_sym) {
        out_error = "Missing symbol 'ae_rules_get' (code=" + std::to_string(::GetLastError()) + ")";
        close_lib(h);
        return false;
    }
    ::ae_rules_get_fn get_fn = nullptr;
    std::memcpy(&get_fn, &raw_sym, sizeof(get_fn));
#else
    auto close_lib = [](void* lib) noexcept {
        if (lib) ::dlclose(lib);
    };
    std::string resolved_so = so_path;
    {
        std::error_code ec;
        const std::filesystem::path p(so_path);
        const bool has_sep = (so_path.find('/') != std::string::npos || so_path.find('\\') != std::string::npos);
        if (has_sep || std::filesystem::exists(p, ec)) {
            const std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
            if (!ec) {
                std::error_code ec2;
                const std::filesystem::path can_p = std::filesystem::weakly_canonical(abs_p, ec2);
                resolved_so = (!ec2 && !can_p.empty()) ? can_p.string() : abs_p.string();
            }
        }
    }
    void* h = dlopen(resolved_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* e = dlerror();
        out_error = e ? std::string(e) : "dlopen failed";
        return false;
    }

    (void)dlerror();
    void* sym = dlsym(h, "ae_rules_get");
    if (!sym) {
        // Capture dlerror() into std::string BEFORE dlclose()!
        const char* e = dlerror();
        out_error = e ? std::string(e) : "Missing symbol 'ae_rules_get'";
        close_lib(h);
        return false;
    }

    ::ae_rules_get_fn get_fn = nullptr;
    std::memcpy(&get_fn, &sym, sizeof(get_fn));
#endif
    ::ae_rules rules{};
    if (get_fn(&rules) != 0 || rules.abi != kAeRulesAbi1 ||
        !rules.describe || !rules.open || !rules.step || !rules.close) {
        out_error = "Invalid ae_rules ABI table or unsupported ABI version";
        close_lib(h);
        return false;
    }

    const ::ae_bytes desc = rules.describe();
    if (!desc.data || desc.size <= 0) {
        out_error = "rules.describe() returned empty metadata";
        close_lib(h);
        return false;
    }

    std::string raw_json(reinterpret_cast<const char*>(desc.data), static_cast<core::usize>(desc.size));
    DescribeMetadata meta{};
    StrictDescribeParser parser(raw_json);
    if (!parser.parse(meta, out_error)) {
        close_lib(h);
        return false;
    }

    int chosen_slot = -1;
    core::u64 chosen_gen = 0u;
    {
        std::lock_guard<std::mutex> lk(g_slots_mutex);
        for (size_t i = 0u; i < kMaxAdapterSlots; ++i) {
            if (!g_slots[i].in_use) {
                g_slots[i].rules      = rules;
                g_slots[i].name       = meta.name;
                g_slots[i].version    = meta.version;
                g_slots[i].tick_ms    = meta.tick_ms;
                g_slots[i].generation += 1u;
                g_slots[i].in_use     = true;
                chosen_slot           = static_cast<int>(i);
                chosen_gen            = g_slots[i].generation;
                break;
            }
        }
    }
    if (chosen_slot < 0) {
        out_error = "All AeRulesToV2Adapter callback slots are busy";
        close_lib(h);
        return false;
    }

    dl_handle_       = h;
    slot_index_      = chosen_slot;
    slot_generation_ = chosen_gen;
    describe_json_   = std::move(raw_json);
    name_            = std::move(meta.name);
    version_         = std::move(meta.version);
    tick_ms_         = meta.tick_ms;

    std::memset(&vtable_, 0, sizeof(vtable_));
    vtable_.abi_version          = AE_ABI_VERSION_2;
    vtable_.struct_size          = sizeof(AeGameV2);
    vtable_.layout_hash          = ae_abi_v2_compute_layout_hash();
    vtable_.state_bytes          = sizeof(RulesV2State);
    vtable_.state_align          = alignof(RulesV2State);
    vtable_.max_entities         = 1024u;
    vtable_.l3_cell_count        = 0u;
    bind_slot_vtable(static_cast<size_t>(slot_index_), vtable_);
    vtable_.check_invariants     = nullptr;
    vtable_.get_l3_cell_name     = nullptr;
    vtable_.get_l3_required_mask = nullptr;
    vtable_.bot_policy           = nullptr;
    vtable_.ext                  = nullptr;
    return true;
}

void AeRulesToV2Adapter::unload() noexcept {
    if (slot_index_ >= 0) {
        std::lock_guard<std::mutex> lk(g_slots_mutex);
        const size_t idx = static_cast<size_t>(slot_index_);
        if (idx < kMaxAdapterSlots && g_slots[idx].in_use && g_slots[idx].generation == slot_generation_) {
            g_slots[idx].rules   = ::ae_rules{};
            g_slots[idx].name.clear();
            g_slots[idx].version.clear();
            g_slots[idx].tick_ms = 0;
            g_slots[idx].generation += 1u;
            g_slots[idx].in_use  = false;
        }
        slot_index_      = -1;
        slot_generation_ = 0u;
    }
    if (dl_handle_) {
#if defined(_WIN32)
        ::FreeLibrary(static_cast<HMODULE>(dl_handle_));
#else
        dlclose(dl_handle_);
#endif
        dl_handle_ = nullptr;
    }
    name_.clear();
    version_.clear();
    describe_json_.clear();
    tick_ms_ = 0;
    std::memset(&vtable_, 0, sizeof(vtable_));
}

const AeGameV2* AeRulesToV2Adapter::v2_table() const noexcept {
    return dl_handle_ ? &vtable_ : nullptr;
}

} // namespace ae::abi
