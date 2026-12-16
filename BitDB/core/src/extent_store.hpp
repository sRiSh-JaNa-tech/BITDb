#pragma once
// ════════════════════════════════════════════════════════════════════════
// extent_store.hpp — Dynamic 128 KB Columnar Extent Store & LRU Cache
//
// Features:
//  - Arbitrary vector dimensions (16..8192+) & FLOAT32 / INT8 quantization
//  - 128 KB NVMe flash-aligned columnar extents with CRC32C integrity
//  - Dynamic elastic radix partition splitting (no static 256-bucket cap!)
//  - Cauchy-Schwarz WAND upper bounds (COSINE/DOT) & Triangle Inequality (L2)
//  - Thread-safe positioned I/O (Windows OVERLAPPED ReadFile / POSIX pread)
//  - Bounded in-process LRU Extent Cache
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <vector>
#include <string>
#include <list>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <fstream>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <random>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#endif

#include "bitdb/types.hpp"
#include "bitdb/simd.hpp"
#include "bitdb/crc32.hpp"
#include "bitdb/hyperplanes.hpp"
#include "wal.hpp"

namespace bitdb {

static constexpr uint32_t CORE_EXTENT_BYTES = 131072; // 128 KB
static constexpr uint32_t CORE_EXTENT_MAGIC = 0x45585435u; // "EXT5"
static constexpr uint32_t CORE_EXTENT_HDR_BYTES = 64;

#pragma pack(push, 1)
struct CoreExtentHeader {
    uint32_t magic;         // CORE_EXTENT_MAGIC
    uint32_t version;       // 5
    uint32_t partition_id;  // dynamic radix partition index
    uint32_t record_count;  // number of records in this extent
    uint32_t dims;          // vector dimension
    uint8_t  quantization;  // 0 = FLOAT32, 1 = INT8
    uint8_t  reserved[3];
    uint32_t payload_crc;   // CRC32C of bytes [64 .. payload_end)
    uint32_t capacity;      // max records packed per extent
    uint8_t  pad[32];
};
#pragma pack(pop)
static_assert(sizeof(CoreExtentHeader) == CORE_EXTENT_HDR_BYTES, "CoreExtentHeader must be 64 bytes");

inline uint32_t compute_extent_capacity(uint32_t dims, Quantization quant, uint32_t override_max = 0) {
    uint32_t code_bytes = simd::binary_code_bytes(dims);
    uint32_t vec_bytes = (quant == Quantization::FLOAT32)
        ? (dims * sizeof(float))
        : (dims * sizeof(int8_t) + sizeof(float)); // int8[dims] + float scale
    uint32_t per_record = code_bytes + vec_bytes + sizeof(uint64_t); // + internal_id
    uint32_t avail = CORE_EXTENT_BYTES - CORE_EXTENT_HDR_BYTES;
    uint32_t cap = std::max(1u, avail / std::max(1u, per_record));
    if (override_max > 0) cap = std::min(cap, override_max);
    return cap;
}

inline uint32_t compute_extent_block_bytes(uint32_t dims, Quantization quant, uint32_t cap) {
    uint32_t code_bytes = simd::binary_code_bytes(dims);
    uint32_t vec_bytes = (quant == Quantization::FLOAT32)
        ? (dims * sizeof(float))
        : (dims * sizeof(int8_t) + sizeof(float));
    uint32_t needed = CORE_EXTENT_HDR_BYTES + cap * (code_bytes + vec_bytes + static_cast<uint32_t>(sizeof(uint64_t)));
    // Round up to multiple of 128 KB (usually exactly 128 KB; >128 KB only for ultra-high dims > 32K)
    uint32_t blocks = (needed + CORE_EXTENT_BYTES - 1) / CORE_EXTENT_BYTES;
    return blocks * CORE_EXTENT_BYTES;
}

struct ExtentMeta {
    uint64_t file_offset = 0;
    uint32_t block_bytes = CORE_EXTENT_BYTES;
    uint32_t record_count = 0;
    uint32_t partition_id = 0;
    std::vector<float> centroid; // [dims]
    float max_radius = 0.0f;     // max ||v - centroid||_2
};

struct RadixPartition {
    uint32_t id = 0;
    uint32_t prefix_bits = 0;   // number of low signature bits defining this partition
    uint32_t prefix_value = 0;  // required value of (signature & ((1<<prefix_bits)-1))
    std::vector<uint32_t> extent_indices;
    uint64_t total_records = 0;
    std::vector<float> centroid;
    float max_radius = 0.0f;
};

// Thread-safe positioned read-only file handle
class PositionedFile {
public:
    PositionedFile() = default;
    ~PositionedFile() { close(); }

    PositionedFile(const PositionedFile&) = delete;
    PositionedFile& operator=(const PositionedFile&) = delete;

    bool open(const std::filesystem::path& path) {
        close();
        path_ = path;
#if defined(_WIN32)
        handle_ = CreateFileW(
            path.wstring().c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            NULL,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            NULL
        );
        if (handle_ == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(handle_, &sz)) { close(); return false; }
        size_ = static_cast<uint64_t>(sz.QuadPart);
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0) { close(); return false; }
        size_ = static_cast<uint64_t>(st.st_size);
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
    }

    bool is_open() const {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    uint64_t size() const { return size_; }

    // Safe for concurrent calls from multiple threads without locking!
    bool pread_exact(uint64_t offset, void* dst, size_t len) const {
        if (!is_open() || offset + len > size_) return false;
        uint8_t* ptr = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            uint64_t cur = offset + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            DWORD to_read = static_cast<DWORD>(std::min<size_t>(len - done, 16u * 1024u * 1024u));
            DWORD got = 0;
            if (!ReadFile(handle_, ptr + done, to_read, &got, &ov) || got == 0) {
                return false;
            }
            done += got;
#else
            ssize_t got = ::pread(fd_, ptr + done, len - done, static_cast<off_t>(offset + done));
            if (got <= 0) return false;
            done += static_cast<size_t>(got);
#endif
        }
        return true;
    }

private:
    std::filesystem::path path_;
    uint64_t size_ = 0;
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// Bounded Thread-Safe LRU Cache for 128 KB Extents
class ExtentLRUCache {
public:
    explicit ExtentLRUCache(size_t max_bytes = 32ULL * 1024 * 1024)
        : max_bytes_(std::max<size_t>(CORE_EXTENT_BYTES * 2, max_bytes)) {}

    std::shared_ptr<const std::vector<uint8_t>> get(uint64_t key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.second);
        return it->second.first;
    }

    void put(uint64_t key, std::shared_ptr<const std::vector<uint8_t>> block) {
        if (!block) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t sz = block->size();
        auto it = map_.find(key);
        if (it != map_.end()) {
            cur_bytes_ -= it->second.first->size();
            it->second.first = std::move(block);
            cur_bytes_ += sz;
            lru_.splice(lru_.begin(), lru_, it->second.second);
        } else {
            lru_.push_front(key);
            map_[key] = {std::move(block), lru_.begin()};
            cur_bytes_ += sz;
        }
        while (cur_bytes_ > max_bytes_ && lru_.size() > 1) {
            uint64_t evict_key = lru_.back();
            lru_.pop_back();
            auto eit = map_.find(evict_key);
            if (eit != map_.end()) {
                cur_bytes_ -= eit->second.first->size();
                map_.erase(eit);
            }
        }
    }

private:
    std::mutex mu_;
    size_t max_bytes_ = 0;
    size_t cur_bytes_ = 0;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, std::pair<std::shared_ptr<const std::vector<uint8_t>>, std::list<uint64_t>::iterator>> map_;
};

// Immutable on-disk extent index for a single MVCC generation
struct ExtentIndex {
    uint64_t generation = 0;
    uint32_t dims = 0;
    Metric metric = Metric::COSINE;
    Quantization quantization = Quantization::FLOAT32;
    uint32_t extent_capacity = 1;
    uint32_t extent_block_bytes = CORE_EXTENT_BYTES;

    std::vector<RadixPartition> partitions;
    std::vector<ExtentMeta> extents;
    std::shared_ptr<PositionedFile> extent_file;
    std::shared_ptr<ExtentLRUCache> cache;

    uint64_t ram_routing_bytes() const {
        uint64_t bytes = 0;
        for (const auto& p : partitions) {
            bytes += sizeof(RadixPartition) + p.centroid.size() * sizeof(float) + p.extent_indices.size() * sizeof(uint32_t);
        }
        for (const auto& e : extents) {
            bytes += sizeof(ExtentMeta) + e.centroid.size() * sizeof(float);
        }
        return bytes;
    }

    // Read & CRC-verify an extent (from LRU cache or positioned SSD read)
    std::shared_ptr<const std::vector<uint8_t>> read_extent(uint32_t ext_idx, bool& cache_hit, bool& crc_ok) const {
        cache_hit = false;
        crc_ok = false;
        if (ext_idx >= extents.size() || !extent_file || !extent_file->is_open()) return nullptr;
        const auto& em = extents[ext_idx];
        uint64_t key = (generation << 32) | static_cast<uint64_t>(ext_idx);
        if (cache) {
            auto cached = cache->get(key);
            if (cached) {
                cache_hit = true;
                crc_ok = true;
                return cached;
            }
        }

        auto buf = std::make_shared<std::vector<uint8_t>>(em.block_bytes);
        if (!extent_file->pread_exact(em.file_offset, buf->data(), em.block_bytes)) {
            return nullptr;
        }
        CoreExtentHeader hdr{};
        std::memcpy(&hdr, buf->data(), sizeof(hdr));
        if (hdr.magic != CORE_EXTENT_MAGIC || hdr.dims != dims || hdr.record_count > hdr.capacity) {
            return nullptr;
        }
        uint32_t actual_crc = crc32c(buf->data() + CORE_EXTENT_HDR_BYTES, em.block_bytes - CORE_EXTENT_HDR_BYTES);
        if (actual_crc != hdr.payload_crc) {
            return nullptr;
        }
        crc_ok = true;
        if (cache) cache->put(key, buf);
        return buf;
    }

    // Decode exact float vector at slot `idx` within an extent block
    void decode_vector(const uint8_t* block, uint32_t cap, uint32_t idx, float* out_vec) const {
        uint32_t code_bytes = simd::binary_code_bytes(dims);
        size_t vec_section = CORE_EXTENT_HDR_BYTES + static_cast<size_t>(cap) * code_bytes;
        if (quantization == Quantization::FLOAT32) {
            const float* src = reinterpret_cast<const float*>(block + vec_section + static_cast<size_t>(idx) * dims * sizeof(float));
            std::memcpy(out_vec, src, dims * sizeof(float));
        } else {
            size_t stride = dims * sizeof(int8_t) + sizeof(float);
            const uint8_t* rec = block + vec_section + static_cast<size_t>(idx) * stride;
            const int8_t* qv = reinterpret_cast<const int8_t*>(rec);
            float scale = 1.0f;
            std::memcpy(&scale, rec + dims, sizeof(float));
            for (uint32_t d = 0; d < dims; ++d) {
                out_vec[d] = static_cast<float>(qv[d]) * scale;
            }
        }
    }

    // Score vector at slot `idx` directly without copying for FLOAT32 or INT8
    float score_slot(const uint8_t* block, uint32_t cap, uint32_t idx,
                     const float* q_f32, const int8_t* q_i8, float q_i8_scale) const {
        uint32_t code_bytes = simd::binary_code_bytes(dims);
        size_t vec_section = CORE_EXTENT_HDR_BYTES + static_cast<size_t>(cap) * code_bytes;
        if (quantization == Quantization::FLOAT32) {
            const float* v = reinterpret_cast<const float*>(block + vec_section + static_cast<size_t>(idx) * dims * sizeof(float));
            if (metric == Metric::L2) return -simd::l2_sq_f32(q_f32, v, dims);
            return simd::dot_f32(q_f32, v, dims); // COSINE vectors are L2-normalized
        } else {
            size_t stride = dims * sizeof(int8_t) + sizeof(float);
            const uint8_t* rec = block + vec_section + static_cast<size_t>(idx) * stride;
            const int8_t* qv = reinterpret_cast<const int8_t*>(rec);
            float v_scale = 1.0f;
            std::memcpy(&v_scale, rec + dims, sizeof(float));
            if (metric == Metric::L2) {
                float dist_sq = 0.0f;
                for (uint32_t d = 0; d < dims; ++d) {
                    float diff = q_f32[d] - (static_cast<float>(qv[d]) * v_scale);
                    dist_sq += diff * diff;
                }
                return -dist_sq;
            }
            int32_t idot = simd::dot_i8(q_i8, qv, dims);
            return static_cast<float>(idot) * q_i8_scale * v_scale;
        }
    }

    uint64_t slot_internal_id(const uint8_t* block, uint32_t cap, uint32_t idx) const {
        uint32_t code_bytes = simd::binary_code_bytes(dims);
        uint32_t vec_bytes = (quantization == Quantization::FLOAT32)
            ? (dims * sizeof(float))
            : (dims * sizeof(int8_t) + sizeof(float));
        size_t id_section = CORE_EXTENT_HDR_BYTES + static_cast<size_t>(cap) * (code_bytes + vec_bytes);
        uint64_t id = 0;
        std::memcpy(&id, block + id_section + static_cast<size_t>(idx) * sizeof(uint64_t), sizeof(uint64_t));
        return id;
    }

    // Save directory metadata (partitions + extent centroids/radii) atomically
    bool save_directory(const std::filesystem::path& path) const {
        ByteWriter w;
        w.write_u32(0x44495235u); // "DIR5"
        w.write_u32(5);
        w.write_u64(generation);
        w.write_u32(dims);
        w.write_u8(static_cast<uint8_t>(metric));
        w.write_u8(static_cast<uint8_t>(quantization));
        w.write_u32(extent_capacity);
        w.write_u32(extent_block_bytes);

        w.write_u32(static_cast<uint32_t>(partitions.size()));
        for (const auto& p : partitions) {
            w.write_u32(p.id);
            w.write_u32(p.prefix_bits);
            w.write_u32(p.prefix_value);
            w.write_u64(p.total_records);
            w.write_u32(static_cast<uint32_t>(p.extent_indices.size()));
            for (uint32_t ei : p.extent_indices) w.write_u32(ei);
            w.write_bytes(p.centroid.data(), dims * sizeof(float));
            w.write_bytes(&p.max_radius, sizeof(float));
        }

        w.write_u32(static_cast<uint32_t>(extents.size()));
        for (const auto& e : extents) {
            w.write_u64(e.file_offset);
            w.write_u32(e.block_bytes);
            w.write_u32(e.record_count);
            w.write_u32(e.partition_id);
            w.write_bytes(e.centroid.data(), dims * sizeof(float));
            w.write_bytes(&e.max_radius, sizeof(float));
        }

        uint32_t crc = crc32c(w.buf.data(), w.buf.size());
        auto tmp = path; tmp += ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(&crc), 4);
        out.write(reinterpret_cast<const char*>(w.buf.data()), w.buf.size());
        out.flush();
        bool ok = out.good();
        out.close();
        if (!ok) return false;
        return atomic_replace_durable(tmp, path);
    }

    bool load_directory(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        in.seekg(0, std::ios::end);
        size_t fsz = static_cast<size_t>(in.tellg());
        if (fsz < 8) return false;
        in.seekg(0, std::ios::beg);
        uint32_t expected_crc = 0;
        in.read(reinterpret_cast<char*>(&expected_crc), 4);
        std::vector<uint8_t> buf(fsz - 4);
        in.read(reinterpret_cast<char*>(buf.data()), buf.size());
        if (!in || crc32c(buf.data(), buf.size()) != expected_crc) return false;

        ByteReader r{buf.data(), buf.size(), 0};
        uint32_t magic = 0, ver = 0;
        uint8_t m = 0, q = 0;
        if (!r.read_u32(magic) || magic != 0x44495235u || !r.read_u32(ver) || ver != 5) return false;
        if (!r.read_u64(generation) || !r.read_u32(dims) || !r.read_u8(m) || !r.read_u8(q) ||
            !r.read_u32(extent_capacity) || !r.read_u32(extent_block_bytes)) return false;
        metric = static_cast<Metric>(m);
        quantization = static_cast<Quantization>(q);

        uint32_t np = 0;
        if (!r.read_u32(np)) return false;
        partitions.resize(np);
        for (uint32_t i = 0; i < np; ++i) {
            auto& p = partitions[i];
            uint32_t ne = 0;
            if (!r.read_u32(p.id) || !r.read_u32(p.prefix_bits) || !r.read_u32(p.prefix_value) ||
                !r.read_u64(p.total_records) || !r.read_u32(ne)) return false;
            p.extent_indices.resize(ne);
            for (uint32_t j = 0; j < ne; ++j) if (!r.read_u32(p.extent_indices[j])) return false;
            p.centroid.resize(dims);
            if (!r.read_bytes(p.centroid.data(), dims * sizeof(float)) ||
                !r.read_bytes(&p.max_radius, sizeof(float))) return false;
        }

        uint32_t total_e = 0;
        if (!r.read_u32(total_e)) return false;
        extents.resize(total_e);
        for (uint32_t i = 0; i < total_e; ++i) {
            auto& e = extents[i];
            if (!r.read_u64(e.file_offset) || !r.read_u32(e.block_bytes) ||
                !r.read_u32(e.record_count) || !r.read_u32(e.partition_id)) return false;
            e.centroid.resize(dims);
            if (!r.read_bytes(e.centroid.data(), dims * sizeof(float)) ||
                !r.read_bytes(&e.max_radius, sizeof(float))) return false;
        }
        return true;
    }
};

// ── Dynamic Elastic Radix Partition Builder ──
// Starts at base depth `ceil(log2(initial_partitions))` and recursively splits
// any partition whose record count exceeds `split_threshold_extents * extent_capacity`!
struct CompactItem {
    uint64_t internal_id;
    uint32_t signature;
    const float* vec; // already normalized if COSINE
};

struct Bucket {
    uint32_t prefix_bits = 0;
    uint32_t prefix_val = 0;
    std::vector<CompactItem> recs;
};

// Assigns each item to its nearest centroid, splitting the work across threads.
inline void kmeans_assign(
    const std::vector<CompactItem>& items,
    const std::vector<float>& centroids,
    uint32_t k, uint32_t dims,
    std::vector<uint32_t>& out
) {
    out.assign(items.size(), 0);
    const size_t n = items.size();
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    size_t nthreads = std::min<size_t>(hw, std::max<size_t>(1, n / 2048));
    auto work = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            float best = std::numeric_limits<float>::max();
            uint32_t arg = 0;
            for (uint32_t c = 0; c < k; ++c) {
                float d = simd::l2_sq_f32(items[i].vec, centroids.data() + static_cast<size_t>(c) * dims, dims);
                if (d < best) { best = d; arg = c; }
            }
            out[i] = arg;
        }
    };
    if (nthreads <= 1) { work(0, n); return; }
    std::vector<std::thread> pool;
    size_t chunk = (n + nthreads - 1) / nthreads;
    for (size_t t = 0; t < nthreads; ++t) {
        size_t lo = t * chunk, hi = std::min(n, lo + chunk);
        if (lo >= hi) break;
        pool.emplace_back(work, lo, hi);
    }
    for (auto& th : pool) th.join();
}

// Lloyd's k-means with k = ceil(n / target_per_part). Centroids are trained on a
// sample (at most 64 points per centroid) and then every item is assigned once.
// Deterministic: seeded RNG, so the same data always gives the same layout.
inline std::vector<uint32_t> kmeans_partition(
    const std::vector<CompactItem>& items,
    uint32_t dims,
    size_t target_per_part,
    uint32_t iterations = 12
) {
    const size_t n = items.size();
    std::vector<uint32_t> assignment(n, 0);
    if (n == 0) return assignment;
    uint32_t k = static_cast<uint32_t>(std::max<size_t>(1, (n + target_per_part - 1) / std::max<size_t>(1, target_per_part)));
    if (k == 1) return assignment;

    std::mt19937_64 rng(0x5EEDB17DBULL);
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);

    size_t sample_n = std::min<size_t>(n, static_cast<size_t>(k) * 64);
    std::vector<CompactItem> sample;
    sample.reserve(sample_n);
    for (size_t i = 0; i < sample_n; ++i) sample.push_back(items[order[i]]);

    std::vector<float> centroids(static_cast<size_t>(k) * dims);
    for (uint32_t c = 0; c < k; ++c) {
        std::copy(sample[c % sample_n].vec, sample[c % sample_n].vec + dims,
                  centroids.begin() + static_cast<size_t>(c) * dims);
    }

    std::vector<uint32_t> sample_assign;
    std::vector<float> sums(static_cast<size_t>(k) * dims);
    std::vector<uint32_t> counts(k);
    for (uint32_t it = 0; it < iterations; ++it) {
        kmeans_assign(sample, centroids, k, dims, sample_assign);
        std::fill(sums.begin(), sums.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0u);
        for (size_t i = 0; i < sample_n; ++i) {
            float* s = sums.data() + static_cast<size_t>(sample_assign[i]) * dims;
            for (uint32_t d = 0; d < dims; ++d) s[d] += sample[i].vec[d];
            counts[sample_assign[i]]++;
        }
        for (uint32_t c = 0; c < k; ++c) {
            float* dst = centroids.data() + static_cast<size_t>(c) * dims;
            if (counts[c] == 0) {
                // Re-seed an empty cluster from a random sample point
                const float* src = sample[rng() % sample_n].vec;
                std::copy(src, src + dims, dst);
                continue;
            }
            float inv = 1.0f / static_cast<float>(counts[c]);
            const float* s = sums.data() + static_cast<size_t>(c) * dims;
            for (uint32_t d = 0; d < dims; ++d) dst[d] = s[d] * inv;
        }
    }

    kmeans_assign(items, centroids, k, dims, assignment);
    return assignment;
}

inline bool build_extent_generation(
    const std::filesystem::path& dir_path,
    uint64_t new_generation,
    const CollectionConfig& cfg,
    const HyperplaneRouter& router,
    const std::vector<CompactItem>& items,
    std::shared_ptr<ExtentLRUCache> shared_cache,
    std::shared_ptr<ExtentIndex>& out_index
) {
    auto idx = std::make_shared<ExtentIndex>();
    idx->generation = new_generation;
    idx->dims = cfg.dimension;
    idx->metric = cfg.metric;
    idx->quantization = cfg.quantization;
    idx->extent_capacity = compute_extent_capacity(cfg.dimension, cfg.quantization, cfg.max_extent_records);
    idx->extent_block_bytes = compute_extent_block_bytes(cfg.dimension, cfg.quantization, idx->extent_capacity);
    idx->cache = std::move(shared_cache);

    (void)router;

    // Partitions are k-means clusters: vectors that are close together land in
    // the same partition, so a query only needs to read the few partitions whose
    // centroids are nearest to it. Each partition targets about two extents.
    const size_t split_limit = std::max<size_t>(
        idx->extent_capacity,
        static_cast<size_t>(cfg.split_threshold_extents) * idx->extent_capacity
    );
    const size_t target_per_part = std::max<size_t>(idx->extent_capacity, split_limit / 2);

    std::vector<Bucket> final_buckets;
    {
        auto assignment = kmeans_partition(items, cfg.dimension, target_per_part);
        uint32_t k = 0;
        for (uint32_t a : assignment) k = std::max(k, a + 1);
        final_buckets.resize(k);
        for (size_t i = 0; i < items.size(); ++i) {
            final_buckets[assignment[i]].recs.push_back(items[i]);
        }
        final_buckets.erase(
            std::remove_if(final_buckets.begin(), final_buckets.end(),
                           [](const Bucket& b) { return b.recs.empty(); }),
            final_buckets.end());
    }

    // Write columnar extent file for this generation
    std::filesystem::path ext_file_path = dir_path / ("extents_gen_" + std::to_string(new_generation) + ".bin");
    std::filesystem::path tmp_ext_path = ext_file_path; tmp_ext_path += ".tmp";

    std::ofstream ext_out(tmp_ext_path, std::ios::binary | std::ios::trunc);
    if (!ext_out) return false;

    uint32_t code_bytes = simd::binary_code_bytes(cfg.dimension);
    uint32_t vec_bytes = (cfg.quantization == Quantization::FLOAT32)
        ? (cfg.dimension * sizeof(float))
        : (cfg.dimension * sizeof(int8_t) + sizeof(float));

    std::vector<uint8_t> block(idx->extent_block_bytes, 0);
    std::vector<float> tmp_f32(cfg.dimension);
    uint64_t cur_offset = 0;

    for (uint32_t p_idx = 0; p_idx < final_buckets.size(); ++p_idx) {
        auto& b = final_buckets[p_idx];
        // Sort by full 32-bit signature for intra-partition locality
        std::sort(b.recs.begin(), b.recs.end(), [](const CompactItem& a, const CompactItem& c) {
            return a.signature < c.signature;
        });

        RadixPartition part;
        part.id = p_idx;
        part.prefix_bits = b.prefix_bits;
        part.prefix_value = b.prefix_val;
        part.total_records = b.recs.size();
        part.centroid.assign(cfg.dimension, 0.0f);

        for (const auto& r : b.recs) {
            for (uint32_t d = 0; d < cfg.dimension; ++d) part.centroid[d] += r.vec[d];
        }
        float inv_p = 1.0f / static_cast<float>(b.recs.size());
        for (uint32_t d = 0; d < cfg.dimension; ++d) part.centroid[d] *= inv_p;
        float p_max_r = 0.0f;
        for (const auto& r : b.recs) {
            float dist = std::sqrt(std::max(0.0f, simd::l2_sq_f32(r.vec, part.centroid.data(), cfg.dimension)));
            if (dist > p_max_r) p_max_r = dist;
        }
        part.max_radius = p_max_r;

        for (size_t start = 0; start < b.recs.size(); start += idx->extent_capacity) {
            size_t end = std::min(b.recs.size(), start + idx->extent_capacity);
            uint32_t count = static_cast<uint32_t>(end - start);

            std::fill(block.begin(), block.end(), 0);
            CoreExtentHeader hdr{};
            hdr.magic = CORE_EXTENT_MAGIC;
            hdr.version = 5;
            hdr.partition_id = p_idx;
            hdr.record_count = count;
            hdr.dims = cfg.dimension;
            hdr.quantization = static_cast<uint8_t>(cfg.quantization);
            hdr.capacity = idx->extent_capacity;

            ExtentMeta em;
            em.file_offset = cur_offset;
            em.block_bytes = idx->extent_block_bytes;
            em.record_count = count;
            em.partition_id = p_idx;
            em.centroid.assign(cfg.dimension, 0.0f);

            size_t codes_off = CORE_EXTENT_HDR_BYTES;
            size_t vecs_off  = codes_off + static_cast<size_t>(idx->extent_capacity) * code_bytes;
            size_t ids_off   = vecs_off + static_cast<size_t>(idx->extent_capacity) * vec_bytes;

            for (uint32_t j = 0; j < count; ++j) {
                const auto& r = b.recs[start + j];
                simd::compute_binary_code_f32(r.vec, cfg.dimension, block.data() + codes_off + static_cast<size_t>(j) * code_bytes);

                if (cfg.quantization == Quantization::FLOAT32) {
                    std::memcpy(block.data() + vecs_off + static_cast<size_t>(j) * vec_bytes,
                                r.vec, cfg.dimension * sizeof(float));
                    for (uint32_t d = 0; d < cfg.dimension; ++d) em.centroid[d] += r.vec[d];
                } else {
                    uint8_t* dst = block.data() + vecs_off + static_cast<size_t>(j) * vec_bytes;
                    int8_t* qdst = reinterpret_cast<int8_t*>(dst);
                    float scale = simd::quantize_f32_to_i8(r.vec, qdst, cfg.dimension);
                    std::memcpy(dst + cfg.dimension, &scale, sizeof(float));
                    // Compute centroid on dequantized vector so WAND bound stays mathematically exact!
                    for (uint32_t d = 0; d < cfg.dimension; ++d) {
                        em.centroid[d] += static_cast<float>(qdst[d]) * scale;
                    }
                }
                std::memcpy(block.data() + ids_off + static_cast<size_t>(j) * sizeof(uint64_t),
                            &r.internal_id, sizeof(uint64_t));
            }

            float inv_c = 1.0f / static_cast<float>(count);
            for (uint32_t d = 0; d < cfg.dimension; ++d) em.centroid[d] *= inv_c;

            float max_r = 0.0f;
            for (uint32_t j = 0; j < count; ++j) {
                idx->decode_vector(block.data(), idx->extent_capacity, j, tmp_f32.data());
                float dist = std::sqrt(std::max(0.0f, simd::l2_sq_f32(tmp_f32.data(), em.centroid.data(), cfg.dimension)));
                if (dist > max_r) max_r = dist;
            }
            em.max_radius = max_r;

            hdr.payload_crc = crc32c(block.data() + CORE_EXTENT_HDR_BYTES,
                                     idx->extent_block_bytes - CORE_EXTENT_HDR_BYTES);
            std::memcpy(block.data(), &hdr, sizeof(hdr));

            ext_out.write(reinterpret_cast<const char*>(block.data()), block.size());
            cur_offset += block.size();

            uint32_t ext_idx = static_cast<uint32_t>(idx->extents.size());
            idx->extents.push_back(std::move(em));
            part.extent_indices.push_back(ext_idx);
        }
        idx->partitions.push_back(std::move(part));
    }

    ext_out.flush();
    bool ok = ext_out.good();
    ext_out.close();
    if (!ok) return false;
    if (!atomic_replace_durable(tmp_ext_path, ext_file_path)) return false;

    std::filesystem::path dir_file_path = dir_path / ("dir_gen_" + std::to_string(new_generation) + ".bin");
    if (!idx->save_directory(dir_file_path)) return false;

    idx->extent_file = std::make_shared<PositionedFile>();
    if (!idx->extents.empty() && !idx->extent_file->open(ext_file_path)) {
        return false;
    }

    out_index = std::move(idx);
    return true;
}

} // namespace bitdb
