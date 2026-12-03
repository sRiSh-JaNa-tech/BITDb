#pragma once
// ════════════════════════════════════════════════════════════════════════
// wal.hpp — Durable CRC32C-Protected Write-Ahead Log with Crash Recovery
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <filesystem>
#include <cstring>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "bitdb/types.hpp"
#include "bitdb/crc32.hpp"

namespace bitdb {

inline bool fsync_file_path(const std::filesystem::path& path) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(
        path.wstring().c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (h == INVALID_HANDLE_VALUE) return false;
    BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    return ok != 0;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

inline bool atomic_replace_durable(const std::filesystem::path& tmpPath, const std::filesystem::path& dstPath) {
    fsync_file_path(tmpPath);
#if defined(_WIN32)
    if (std::filesystem::exists(dstPath)) {
        if (ReplaceFileW(dstPath.wstring().c_str(), tmpPath.wstring().c_str(),
                         NULL, REPLACEFILE_IGNORE_MERGE_ERRORS, NULL, NULL)) {
            return true;
        }
    }
    return MoveFileExW(tmpPath.wstring().c_str(), dstPath.wstring().c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(tmpPath, dstPath, ec);
    if (ec) return false;
    int dfd = ::open(dstPath.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
    return true;
#endif
}

// Binary serialization helpers for WAL & metadata payloads
struct ByteWriter {
    std::vector<uint8_t> buf;

    void write_u8(uint8_t v) { buf.push_back(v); }
    void write_u32(uint32_t v) {
        size_t p = buf.size(); buf.resize(p + 4); std::memcpy(buf.data() + p, &v, 4);
    }
    void write_u64(uint64_t v) {
        size_t p = buf.size(); buf.resize(p + 8); std::memcpy(buf.data() + p, &v, 8);
    }
    void write_i64(int64_t v) {
        size_t p = buf.size(); buf.resize(p + 8); std::memcpy(buf.data() + p, &v, 8);
    }
    void write_f64(double v) {
        size_t p = buf.size(); buf.resize(p + 8); std::memcpy(buf.data() + p, &v, 8);
    }
    void write_bytes(const void* data, size_t n) {
        if (n == 0) return;
        size_t p = buf.size(); buf.resize(p + n); std::memcpy(buf.data() + p, data, n);
    }
    void write_string(const std::string& s) {
        write_u32(static_cast<uint32_t>(s.size()));
        write_bytes(s.data(), s.size());
    }
    void write_metadata(const MetadataMap& meta) {
        write_u32(static_cast<uint32_t>(meta.size()));
        for (const auto& [k, v] : meta) {
            write_string(k);
            if (std::holds_alternative<bool>(v)) {
                write_u8(1); write_u8(std::get<bool>(v) ? 1 : 0);
            } else if (std::holds_alternative<int64_t>(v)) {
                write_u8(2); write_i64(std::get<int64_t>(v));
            } else if (std::holds_alternative<double>(v)) {
                write_u8(3); write_f64(std::get<double>(v));
            } else if (std::holds_alternative<std::string>(v)) {
                write_u8(4); write_string(std::get<std::string>(v));
            } else {
                write_u8(0);
            }
        }
    }
};

struct ByteReader {
    const uint8_t* data;
    size_t len;
    size_t pos = 0;

    bool ok(size_t need) const { return pos + need <= len; }

    bool read_u8(uint8_t& v) {
        if (!ok(1)) return false;
        v = data[pos++]; return true;
    }
    bool read_u32(uint32_t& v) {
        if (!ok(4)) return false;
        std::memcpy(&v, data + pos, 4); pos += 4; return true;
    }
    bool read_u64(uint64_t& v) {
        if (!ok(8)) return false;
        std::memcpy(&v, data + pos, 8); pos += 8; return true;
    }
    bool read_i64(int64_t& v) {
        if (!ok(8)) return false;
        std::memcpy(&v, data + pos, 8); pos += 8; return true;
    }
    bool read_f64(double& v) {
        if (!ok(8)) return false;
        std::memcpy(&v, data + pos, 8); pos += 8; return true;
    }
    bool read_bytes(void* dst, size_t n) {
        if (!ok(n)) return false;
        if (n > 0) std::memcpy(dst, data + pos, n);
        pos += n; return true;
    }
    bool read_string(std::string& s) {
        uint32_t n = 0;
        if (!read_u32(n) || !ok(n)) return false;
        s.assign(reinterpret_cast<const char*>(data + pos), n);
        pos += n; return true;
    }
    bool read_metadata(MetadataMap& meta) {
        meta.clear();
        uint32_t count = 0;
        if (!read_u32(count)) return false;
        for (uint32_t i = 0; i < count; ++i) {
            std::string k;
            uint8_t tag = 0;
            if (!read_string(k) || !read_u8(tag)) return false;
            if (tag == 1) {
                uint8_t b = 0; if (!read_u8(b)) return false;
                meta[std::move(k)] = (b != 0);
            } else if (tag == 2) {
                int64_t iv = 0; if (!read_i64(iv)) return false;
                meta[std::move(k)] = iv;
            } else if (tag == 3) {
                double dv = 0; if (!read_f64(dv)) return false;
                meta[std::move(k)] = dv;
            } else if (tag == 4) {
                std::string sv; if (!read_string(sv)) return false;
                meta[std::move(k)] = std::move(sv);
            } else {
                meta[std::move(k)] = std::monostate{};
            }
        }
        return true;
    }
};

enum class WalOp : uint8_t {
    UPSERT = 1,
    DELETE_ID = 2
};

struct WalEntry {
    WalOp op = WalOp::UPSERT;
    uint64_t lsn = 0;
    UpsertRecord record; // for UPSERT; for DELETE_ID only record.id is populated
};

class WriteAheadLog {
public:
    static constexpr uint32_t FRAME_MAGIC = 0x57414C35u; // "WAL5"

#pragma pack(push, 1)
    struct FrameHeader {
        uint32_t magic;
        uint8_t  op;
        uint8_t  reserved[3];
        uint64_t lsn;
        uint32_t payload_len;
        uint32_t payload_crc;
    };
#pragma pack(pop)
    static_assert(sizeof(FrameHeader) == 24, "WAL FrameHeader must be 24 bytes");

    WriteAheadLog() = default;

    bool open(const std::filesystem::path& path, SyncMode mode) {
        path_ = path;
        sync_mode_ = mode;
        std::filesystem::create_directories(path_.parent_path());
        if (!std::filesystem::exists(path_)) {
            std::ofstream create(path_, std::ios::binary | std::ios::trunc);
            if (!create) return false;
        }
        return true;
    }

    // Recover all valid records from WAL. Any corrupt/torn tail is cleanly truncated.
    bool recover(std::vector<WalEntry>& out_entries, uint64_t& out_max_lsn, uint32_t expected_dim) {
        out_entries.clear();
        out_max_lsn = 0;
        if (!std::filesystem::exists(path_)) return true;

        std::ifstream in(path_, std::ios::binary);
        if (!in) return false;

        uint64_t valid_offset = 0;
        bool truncated_tail = false;

        while (true) {
            FrameHeader hdr{};
            in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (in.gcount() == 0) break;
            if (static_cast<size_t>(in.gcount()) != sizeof(hdr) || hdr.magic != FRAME_MAGIC) {
                truncated_tail = true;
                break;
            }
            if (hdr.payload_len > (64u * 1024u * 1024u)) { // sanity limit 64 MB per frame
                truncated_tail = true;
                break;
            }
            std::vector<uint8_t> payload(hdr.payload_len);
            if (hdr.payload_len > 0) {
                in.read(reinterpret_cast<char*>(payload.data()), hdr.payload_len);
                if (static_cast<size_t>(in.gcount()) != hdr.payload_len) {
                    truncated_tail = true;
                    break;
                }
            }
            if (crc32c(payload.data(), payload.size()) != hdr.payload_crc) {
                truncated_tail = true;
                break;
            }

            WalEntry entry;
            entry.op = static_cast<WalOp>(hdr.op);
            entry.lsn = hdr.lsn;

            ByteReader reader{payload.data(), payload.size(), 0};
            if (!reader.read_string(entry.record.id)) {
                truncated_tail = true;
                break;
            }
            if (entry.op == WalOp::UPSERT) {
                uint32_t dim = 0;
                if (!reader.read_u32(dim) || dim != expected_dim) {
                    truncated_tail = true;
                    break;
                }
                entry.record.vector.resize(dim);
                if (!reader.read_bytes(entry.record.vector.data(), dim * sizeof(float))) {
                    truncated_tail = true;
                    break;
                }
                if (!reader.read_metadata(entry.record.metadata) ||
                    !reader.read_string(entry.record.document)) {
                    truncated_tail = true;
                    break;
                }
            }

            out_max_lsn = std::max(out_max_lsn, hdr.lsn);
            out_entries.push_back(std::move(entry));
            valid_offset += sizeof(hdr) + hdr.payload_len;
        }
        in.close();

        if (truncated_tail) {
            std::error_code ec;
            std::filesystem::resize_file(path_, valid_offset, ec);
        }
        next_lsn_ = out_max_lsn + 1;
        return true;
    }

    bool append_batch(const std::vector<WalEntry>& entries, bool force_sync = false) {
        if (entries.empty()) return true;
        std::ofstream out(path_, std::ios::binary | std::ios::app);
        if (!out) return false;

        for (const auto& entry : entries) {
            ByteWriter w;
            w.write_string(entry.record.id);
            if (entry.op == WalOp::UPSERT) {
                uint32_t dim = static_cast<uint32_t>(entry.record.vector.size());
                w.write_u32(dim);
                w.write_bytes(entry.record.vector.data(), dim * sizeof(float));
                w.write_metadata(entry.record.metadata);
                w.write_string(entry.record.document);
            }

            FrameHeader hdr{};
            hdr.magic = FRAME_MAGIC;
            hdr.op = static_cast<uint8_t>(entry.op);
            hdr.lsn = entry.lsn;
            hdr.payload_len = static_cast<uint32_t>(w.buf.size());
            hdr.payload_crc = crc32c(w.buf.data(), w.buf.size());

            out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            if (!w.buf.empty()) {
                out.write(reinterpret_cast<const char*>(w.buf.data()), w.buf.size());
            }
        }
        out.flush();
        bool ok = out.good();
        out.close();
        if (!ok) return false;

        if (force_sync || sync_mode_ == SyncMode::ALWAYS || sync_mode_ == SyncMode::BATCH) {
            fsync_file_path(path_);
        }
        return true;
    }

    bool truncate() {
        std::ofstream out(path_, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.flush();
        out.close();
        if (sync_mode_ != SyncMode::NONE) {
            fsync_file_path(path_);
        }
        return true;
    }

    uint64_t allocate_lsn() { return next_lsn_++; }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
    SyncMode sync_mode_ = SyncMode::BATCH;
    uint64_t next_lsn_ = 1;
};

} // namespace bitdb
