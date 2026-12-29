// engine/modules/session/src/tail.cpp — Promoted 1MB mmap Write-Ahead Log ("AET1").
#include "ae/session/session.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ae::session {

namespace {

constexpr int32_t kTailMagic = 0x31544541; // "AET1"

std::vector<uint8_t> readAllBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw SessionError("FILE_NOT_FOUND", "Cannot open file: " + path, path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw SessionError("READ_FAILED", "Cannot stat file: " + path, path);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw SessionError("READ_FAILED", "Cannot read file: " + path, path);
    }
    return buf;
}

} // namespace

Tail::Tail(const std::string& p) : path_(p) {
    std::filesystem::path f(p);
    if (f.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(f.parent_path(), ec);
    }
#if defined(_WIN32)
    HANDLE h = CreateFileW(f.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS, 0, nullptr);
    HANDLE m = (h == INVALID_HANDLE_VALUE)
        ? nullptr
        : CreateFileMappingW(h, nullptr, PAGE_READWRITE, 0, static_cast<DWORD>(kSize), nullptr);
    void* at = m ? MapViewOfFile(m, FILE_MAP_WRITE, 0, 0, kSize) : nullptr;
    if (m) CloseHandle(m);
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
    int d = ::open(f.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    void* at = nullptr;
    if (d >= 0 && ::ftruncate(d, static_cast<off_t>(kSize)) == 0) {
        at = ::mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, d, 0);
        if (at == MAP_FAILED) at = nullptr;
    }
    if (d >= 0) ::close(d);
#endif
    if (!at) {
        throw SessionError("WRITE_FAILED", "Failed to mmap tail.log WAL: " + p, p);
    }
    head_ = static_cast<Head*>(at);
    std::memset(at, 0, 65536);
    head_->magic = kTailMagic;
    head_->reserved = 0;
    head_->base.store(0, std::memory_order_release);
    head_->len.store(0, std::memory_order_release);
}

Tail::~Tail() {
    if (!head_) return;
#if defined(_WIN32)
    UnmapViewOfFile(head_);
#else
    ::munmap(head_, kSize);
#endif
    head_ = nullptr;
}

void Tail::reset(uint64_t base) {
    head_->len.store(0, std::memory_order_release);
    head_->base.store(base, std::memory_order_release);
}

bool Tail::tryAdd(std::string_view s) noexcept {
    if (!head_) return false;
    const uint64_t n = head_->len.load(std::memory_order_relaxed);
    if (n > kRoom || s.size() > static_cast<size_t>(kRoom - n)) return false;
    if (!s.empty()) {
        std::memcpy(reinterpret_cast<char*>(head_ + 1) + n, s.data(), s.size());
    }
    head_->len.store(n + s.size(), std::memory_order_release);
    return true;
}

void Tail::add(std::string_view s) {
    if (!tryAdd(s)) {
        throw SessionError("WAL_OVERFLOW", "tail.log WAL entry exceeds remaining mapped capacity", path_);
    }
}

std::string Tail::whole(const std::string& record) {
    auto b = readAllBytes(record);
    std::string r(reinterpret_cast<const char*>(b.data()), b.size());

    const auto sep = record.find_last_of("/\\");
    const std::string file = record.substr(sep == std::string::npos ? 0u : sep + 1u);
    const std::string tailPath = record.substr(0u, record.size() - file.size()) + "tail.log";
    if (file != "record.jsonl" || !std::filesystem::exists(tailPath)) {
        return r;
    }
    auto t = readAllBytes(tailPath);
    if (t.size() != kSize) {
        throw SessionError("WAL_CORRUPT",
                           "Malformed tail.log WAL size (expected " + std::to_string(kSize) +
                               " bytes, got " + std::to_string(t.size()) + "): " + tailPath,
                           tailPath);
    }

    int32_t magic = 0;
    uint64_t base = 0;
    uint64_t len = 0;
    std::memcpy(&magic, t.data(), 4);
    std::memcpy(&base, t.data() + 8, 8);
    std::memcpy(&len, t.data() + 16, 8);
    if (magic != kTailMagic) {
        throw SessionError("WAL_CORRUPT", "Invalid tail.log WAL magic: " + tailPath, tailPath);
    }
    if (len > kRoom) {
        throw SessionError("WAL_CORRUPT", "Corrupt tail.log WAL length exceeds mapped room: " + tailPath, tailPath);
    }
    if (base > static_cast<uint64_t>(r.size())) {
        throw SessionError("WAL_CORRUPT",
                           "Corrupt tail.log WAL base offset exceeds record.jsonl size: " + tailPath,
                           tailPath);
    }
    // Valid already-flushed tail: every byte in [base, base + len) is already present in record.jsonl.
    const uint64_t alreadyInRecord = static_cast<uint64_t>(r.size()) - base;
    if (len <= alreadyInRecord) {
        return r;
    }
    const size_t offsetInTail = static_cast<size_t>(alreadyInRecord);
    const size_t appendLen = static_cast<size_t>(len - alreadyInRecord);
    r.append(reinterpret_cast<const char*>(t.data() + sizeof(Head) + offsetInTail), appendLen);
    return r;
}

} // namespace ae::session
