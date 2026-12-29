#pragma once
// include/ae/fd_io.hpp — Single-open TOCTOU-free file reader (open -> fstat -> read -> SHA-256 on same fd).

#include "ae/sha256.hpp"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#  include <filesystem>
#  include <fstream>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace ae {

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) : fd_(fd) {}
    ~UniqueFd() { reset(); }

    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;

    UniqueFd(UniqueFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    void reset(int new_fd = -1) {
#if !defined(_WIN32)
        if (fd_ >= 0) ::close(fd_);
#endif
        fd_ = new_fd;
    }

    int get() const { return fd_; }
    bool valid() const { return fd_ >= 0; }
    int release() {
        int old = fd_;
        fd_ = -1;
        return old;
    }

private:
    int fd_ = -1;
};

struct CheckedFile {
    std::string path;
    std::vector<uint8_t> bytes;
    std::string sha256;
    uint64_t size = 0;
    UniqueFd fd; // populated only when keep_fd == true (rewound to offset 0)
};

// Opens a regular file once (O_RDONLY | O_NOFOLLOW), checks fstat(), reads all bytes from that
// exact descriptor, computes SHA-256 over the read buffer, and optionally keeps the fd rewound to 0
// so subsequent consumers (e.g., dlopen("/proc/self/fd/<fd>")) never reopen the path (eliminates TOCTOU).
inline CheckedFile readRegularFileOnce(const std::string& path,
                                       bool keep_fd = false,
                                       uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL) {
#if defined(_WIN32)
    (void)keep_fd;
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!std::filesystem::is_regular_file(p, ec)) {
        throw std::runtime_error("Path is not a regular file: " + path);
    }
    const uint64_t expected_sz = std::filesystem::file_size(p, ec);
    if (ec) {
        throw std::runtime_error("file_size failed for '" + path + "'");
    }
    if (expected_sz > max_bytes) {
        throw std::runtime_error("File exceeds maximum allowed size (" + std::to_string(max_bytes) +
                                 " B): " + path);
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open regular file '" + path + "'");
    }
    CheckedFile out;
    out.path = path;
    out.bytes.resize(static_cast<size_t>(expected_sz));
    if (expected_sz > 0u) {
        ifs.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(expected_sz));
        if (static_cast<uint64_t>(ifs.gcount()) != expected_sz) {
            throw std::runtime_error("File truncated during read: " + path);
        }
    }
    Sha256 hasher;
    if (!out.bytes.empty()) hasher.update(out.bytes.data(), out.bytes.size());
    auto digest = hasher.finalBytes();
    out.sha256 = Sha256::toHex(digest.data(), digest.size());
    out.size = expected_sz;
    return out;
#else
    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    if (!keep_fd) {
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
    }

    int raw_fd = ::open(path.c_str(), flags);
    if (raw_fd < 0) {
        throw std::runtime_error("Cannot open regular file '" + path + "': " + std::strerror(errno));
    }
    UniqueFd ufd(raw_fd);

    struct stat st{};
    if (::fstat(ufd.get(), &st) != 0) {
        throw std::runtime_error("fstat failed for '" + path + "': " + std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        throw std::runtime_error("Path is not a regular file: " + path);
    }
    if (st.st_size < 0) {
        throw std::runtime_error("Negative file size for: " + path);
    }
    const uint64_t expected_sz = static_cast<uint64_t>(st.st_size);
    if (expected_sz > max_bytes) {
        throw std::runtime_error("File exceeds maximum allowed size (" + std::to_string(max_bytes) +
                                 " B): " + path);
    }

    CheckedFile out;
    out.path = path;
    out.bytes.resize(static_cast<size_t>(expected_sz));

    Sha256 hasher;
    uint64_t total = 0;
    while (total < expected_sz) {
        ssize_t n = ::read(ufd.get(),
                           out.bytes.data() + static_cast<size_t>(total),
                           static_cast<size_t>(expected_sz - total));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("read failed for '" + path + "': " + std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("File truncated during read (TOCTOU/concurrent write): " + path);
        }
        hasher.update(out.bytes.data() + static_cast<size_t>(total), static_cast<size_t>(n));
        total += static_cast<uint64_t>(n);
    }

    // Confirm EOF (no concurrent append past fstat size)
    uint8_t extra = 0;
    ssize_t tail = ::read(ufd.get(), &extra, 1);
    if (tail > 0) {
        throw std::runtime_error("File grew during read (TOCTOU/concurrent write): " + path);
    }

    auto digest = hasher.finalBytes();
    out.sha256 = Sha256::toHex(digest.data(), digest.size());
    out.size = total;

    if (keep_fd) {
        if (::lseek(ufd.get(), 0, SEEK_SET) != 0) {
            throw std::runtime_error("lseek(0) failed for '" + path + "': " + std::strerror(errno));
        }
        out.fd = std::move(ufd);
    }
    return out;
#endif
}

} // namespace ae
