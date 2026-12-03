#pragma once
// ════════════════════════════════════════════════════════════════════════
// StorageFormat.h — Single Source of Truth for Prototype-4 Binary Formats
//
// Shared across Build.cpp, Search.cpp, test_suite.cpp, print_catalog.cpp,
// and print_segment_dir.cpp to eliminate on-disk struct drift.
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <string>
#include <sstream>
#include <iomanip>
#include <filesystem>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "Routing.h"

namespace BitDB {

static constexpr uint32_t FORMAT_MAGIC   = 0x42444234u; // "BDB4"
static constexpr uint32_t FORMAT_VERSION = 4;

static constexpr uint32_t EXTENT_BYTES     = 131072; // 128 KB NVMe-aligned
static constexpr uint32_t EXTENT_CAPACITY  = 283;
static constexpr uint32_t HEADER_BYTES     = 512;
static constexpr uint32_t CODES_BYTES      = EXTENT_CAPACITY * BINARY_CODE_BYTES; // 13584
static constexpr uint32_t STAGE1_BYTES     = HEADER_BYTES + CODES_BYTES;          // 14096
static constexpr uint32_t EMBEDDINGS_BYTES = EXTENT_CAPACITY * DIMS;              // 108672
static constexpr uint32_t METADATA_BYTES   = EXTENT_CAPACITY * 28;                // 7924
static constexpr uint32_t PADDING_BYTES    = EXTENT_BYTES - (STAGE1_BYTES + EMBEDDINGS_BYTES + METADATA_BYTES); // 380

#pragma pack(push, 1)

struct SegDirHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_segments;
    uint32_t reserved;
};
static_assert(sizeof(SegDirHeader) == 16, "SegDirHeader must be 16 bytes");

struct SegEntry {
    uint64_t chunk_store_offset;   // byte offset of primary extent in chunk_store.bin
    uint32_t chunk_count;          // number of chunk records in primary extent
    uint32_t ext_chain_head;       // 0 if single extent, or 1-based index into segment_extents.bin
    float    centroid[DIMS];       // WAND bound: extent centroid
    float    max_radius;           // WAND bound: max distance to centroid
};
static_assert(sizeof(SegEntry) == 1556, "SegEntry must be 1556 bytes");

struct ExtentNode {
    uint64_t chunk_store_offset;
    uint32_t chunk_count;
    uint32_t next_extent_idx;      // 0 if end of chain, or 1-based index
    float    centroid[DIMS];       // WAND bound: extent centroid
    float    max_radius;           // WAND bound: max distance to centroid
};
static_assert(sizeof(ExtentNode) == 1556, "ExtentNode must be 1556 bytes");

struct ExtentHeader {
    uint32_t extent_id;
    uint32_t record_count;
    uint32_t next_extent_idx;
    uint32_t crc32;                // CRC32C over binary_codes + embeddings + metadata (0 for legacy)
    uint8_t  reserved[496];
};
static_assert(sizeof(ExtentHeader) == HEADER_BYTES, "ExtentHeader must be 512 bytes");

struct ChunkRecordMeta {
    uint64_t text_offset;
    uint32_t text_length;
    uint32_t doc_id;
    uint32_t page_num;
    uint32_t chunk_idx_in_page;
    uint32_t signature;
};
static_assert(sizeof(ChunkRecordMeta) == 28, "ChunkRecordMeta must be 28 bytes");

struct ExtentBlock {
    ExtentHeader    header;
    uint8_t         binary_codes[EXTENT_CAPACITY][BINARY_CODE_BYTES];
    int8_t          embeddings[EXTENT_CAPACITY][DIMS];
    ChunkRecordMeta metadata[EXTENT_CAPACITY];
    uint8_t         padding[PADDING_BYTES];
};
static_assert(sizeof(ExtentBlock) == EXTENT_BYTES, "ExtentBlock must be exactly 128 KB");

struct CatalogHeader {
    uint32_t num_docs;
    uint32_t active_docs;
};
static_assert(sizeof(CatalogHeader) == 8, "CatalogHeader must be 8 bytes");

struct DocEntry {
    uint32_t doc_id;               //   4
    uint32_t page_count;           //   4
    uint64_t chunk_store_start;    //   8
    uint32_t chunk_count;          //   4
    uint32_t is_deleted;           //   4 — 0 = active, 1 = tombstoned
    uint64_t file_size;            //   8
    uint64_t last_write_time;      //   8
    char     filename[216];        // 216 — null-terminated PDF filename
};
static_assert(sizeof(DocEntry) == 256, "DocEntry must be 256 bytes");

#pragma pack(pop)

// ────────────────────────────────────────────────────────────────────────
// Durable File Sync & Atomic Commit Helpers
// ────────────────────────────────────────────────────────────────────────

inline bool fsync_path(const std::filesystem::path& filePath) {
#if defined(_WIN32)
    HANDLE h = CreateFileW(
        filePath.wstring().c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (h == INVALID_HANDLE_VALUE) return false;
    BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    return ok != 0;
#else
    int fd = ::open(filePath.c_str(), O_RDONLY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

inline bool fsync_directory(const std::filesystem::path& dirPath) {
#if defined(_WIN32)
    (void)dirPath;
    return true; // Windows FlushFileBuffers + MOVEFILE_WRITE_THROUGH commits metadata
#else
    int fd = ::open(dirPath.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

inline bool atomic_commit_file_durable(const std::filesystem::path& tmpPath, const std::filesystem::path& dstPath) {
    // 1. Flush tmp payload to stable storage before rename
    fsync_path(tmpPath);

#if defined(_WIN32)
    if (std::filesystem::exists(dstPath)) {
        if (ReplaceFileW(dstPath.wstring().c_str(), tmpPath.wstring().c_str(),
                         NULL, REPLACEFILE_IGNORE_MERGE_ERRORS, NULL, NULL)) {
            return true;
        }
    }
    if (MoveFileExW(tmpPath.wstring().c_str(), dstPath.wstring().c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    return false;
#else
    std::error_code ec;
    std::filesystem::rename(tmpPath, dstPath, ec);
    if (ec) return false;
    fsync_directory(dstPath.parent_path());
    return true;
#endif
}

// ────────────────────────────────────────────────────────────────────────
// RFC 8259 Compliant JSON String Escaping
// ────────────────────────────────────────────────────────────────────────

inline std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 16);
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

} // namespace BitDB
