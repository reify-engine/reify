#pragma once
// ae/verify/cli_parse.hpp — Shared strict CLI & JSON integer/range parsing helpers.
// Rejects empty strings, leading signs for unsigned values, trailing junk, ERANGE overflow,
// and out-of-range values BEFORE narrowing to narrower integer types.

#include "ae/json.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ae::verify {

[[nodiscard]] inline uint64_t parseStrictU64Range(const std::string& raw,
                                                  const char* cmd,
                                                  const char* flag,
                                                  uint64_t min_val,
                                                  uint64_t max_val) {
    if (raw.empty()) {
        throw std::runtime_error(std::string(cmd) + ": empty integer for " + flag);
    }
    const char c0 = raw[0];
    if (c0 == '-' || c0 == '+' || c0 == ' ' || c0 == '\t' || c0 == '\r' || c0 == '\n') {
        throw std::runtime_error(std::string(cmd) + ": invalid unsigned integer for " + flag + ": " + raw);
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 0);
    if (errno == ERANGE || !end || *end != '\0') {
        throw std::runtime_error(std::string(cmd) + ": invalid or out-of-range integer for " + flag + ": " + raw);
    }
    const uint64_t u = static_cast<uint64_t>(v);
    if (u < min_val || u > max_val) {
        throw std::runtime_error(std::string(cmd) + ": value for " + flag + " out of allowed range [" +
                                 std::to_string(min_val) + ", " + std::to_string(max_val) + "]: " + raw);
    }
    return u;
}

[[nodiscard]] inline uint32_t parseStrictU32Range(const std::string& raw,
                                                  const char* cmd,
                                                  const char* flag,
                                                  uint32_t min_val,
                                                  uint32_t max_val) {
    return static_cast<uint32_t>(parseStrictU64Range(raw, cmd, flag, min_val, max_val));
}

[[nodiscard]] inline uint64_t parseStrictJsonU64Range(const Json& obj,
                                                      const char* key,
                                                      const char* cmd,
                                                      uint64_t min_val,
                                                      uint64_t max_val) {
    const Json& v = obj.at(key);
    uint64_t u = 0u;
    if (v.isUInt()) {
        u = v.asU64();
    } else if (v.isInt()) {
        const int64_t iv = v.asInt();
        if (iv < 0) {
            throw std::runtime_error(std::string(cmd) + ": JSON field '" + key + "' must be non-negative");
        }
        u = static_cast<uint64_t>(iv);
    } else {
        throw std::runtime_error(std::string(cmd) + ": JSON field '" + key + "' must be an unsigned integer");
    }
    if (u < min_val || u > max_val) {
        throw std::runtime_error(std::string(cmd) + ": JSON field '" + key + "' out of allowed range [" +
                                 std::to_string(min_val) + ", " + std::to_string(max_val) + "]");
    }
    return u;
}

[[nodiscard]] inline uint32_t parseStrictJsonU32Range(const Json& obj,
                                                      const char* key,
                                                      const char* cmd,
                                                      uint32_t min_val,
                                                      uint32_t max_val) {
    return static_cast<uint32_t>(parseStrictJsonU64Range(obj, key, cmd, min_val, max_val));
}

} // namespace ae::verify
