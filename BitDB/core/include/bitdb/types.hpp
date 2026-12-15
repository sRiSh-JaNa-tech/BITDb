#pragma once
// ════════════════════════════════════════════════════════════════════════
// bitdb/types.hpp — Core Data Model for Production BitDB Engine
// ════════════════════════════════════════════════════════════════════════

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <variant>
#include <optional>
#include <cmath>

namespace bitdb {

enum class Metric : uint8_t {
    COSINE = 0, // Higher similarity = closer; stored vectors L2-normalized, score in [-1, 1]
    DOT    = 1, // Higher inner product = closer
    L2     = 2  // Lower Euclidean distance = closer; internal score = -l2_sq, returned distance = l2_sq
};

enum class Quantization : uint8_t {
    FLOAT32 = 0, // Full 32-bit float storage per dimension
    INT8    = 1  // Per-vector symmetric int8 quantization + float32 scale
};

enum class SyncMode : uint8_t {
    ALWAYS = 0, // fsync every WAL append (strictest durability)
    BATCH  = 1, // fsync per batch / commit
    NONE   = 2  // OS page cache only (highest throughput)
};

struct CollectionConfig {
    std::string name;
    uint32_t dimension = 384;
    Metric metric = Metric::COSINE;
    Quantization quantization = Quantization::FLOAT32;
    SyncMode sync_mode = SyncMode::BATCH;
    uint32_t initial_partitions = 16;      // Dynamic radix starts small and splits on demand
    uint32_t max_extent_records = 0;       // 0 = auto-fit to 128 KB flash-aligned extent
    uint32_t split_threshold_extents = 4;  // Split partition when chain exceeds N extents
    uint32_t extent_cache_mb = 32;         // Bounded in-process LRU extent cache
    uint32_t wal_compact_threshold = 4096; // Auto-compact WAL after N mutations (0 = manual)
};

// Typed metadata value (matches ChromaDB / Pinecone scalar types)
using MetadataValue = std::variant<std::monostate, bool, int64_t, double, std::string>;
using MetadataMap   = std::unordered_map<std::string, MetadataValue>;

// Recursive metadata filter AST ($eq, $ne, $gt, $gte, $lt, $lte, $in, $and, $or, $not)
enum class FilterOp : uint8_t {
    EQ, NE, GT, GTE, LT, LTE, IN_LIST, AND, OR, NOT
};

struct FilterExpr {
    FilterOp op = FilterOp::EQ;
    std::string field;
    MetadataValue value;
    std::vector<MetadataValue> values; // for IN
    std::vector<FilterExpr> children;  // for AND / OR / NOT

    static FilterExpr eq(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::EQ; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr ne(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::NE; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr gt(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::GT; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr gte(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::GTE; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr lt(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::LT; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr lte(std::string f, MetadataValue v) {
        FilterExpr e; e.op = FilterOp::LTE; e.field = std::move(f); e.value = std::move(v); return e;
    }
    static FilterExpr in_list(std::string f, std::vector<MetadataValue> vs) {
        FilterExpr e; e.op = FilterOp::IN_LIST; e.field = std::move(f); e.values = std::move(vs); return e;
    }
    static FilterExpr and_all(std::vector<FilterExpr> cs) {
        FilterExpr e; e.op = FilterOp::AND; e.children = std::move(cs); return e;
    }
    static FilterExpr or_any(std::vector<FilterExpr> cs) {
        FilterExpr e; e.op = FilterOp::OR; e.children = std::move(cs); return e;
    }
    static FilterExpr not_expr(FilterExpr c) {
        FilterExpr e; e.op = FilterOp::NOT; e.children.push_back(std::move(c)); return e;
    }
};

struct UpsertRecord {
    std::string id;
    std::vector<float> vector;
    MetadataMap metadata;
    std::string document; // Optional raw text for RAG / BM25 hybrid search
};

struct StoredRecord {
    std::string id;
    std::vector<float> vector;
    MetadataMap metadata;
    std::string document;
};

struct SearchQuery {
    std::vector<float> vector;
    uint32_t top_k = 10;
    uint32_t probes = 0; // 0 = adaptive/default
    std::optional<FilterExpr> filter;
    std::string text_query;     // Optional lexical query for hybrid BM25 + dense RRF
    float hybrid_alpha = 0.7f;  // Weight for dense vs lexical when text_query is non-empty
    bool include_vectors = false;
    bool include_metadata = true;
    bool include_documents = true;
};

struct SearchHit {
    std::string id;
    float score = 0.0f;    // Higher is better (cosine sim, dot product, or -L2^2)
    float distance = 0.0f; // Lower is better (1 - cosine, -dot, or L2^2)
    MetadataMap metadata;
    std::string document;
    std::vector<float> vector;
};

struct SearchStats {
    double total_ms = 0.0;
    double io_ms = 0.0;
    uint32_t partitions_probed = 0;
    uint32_t extents_read = 0;
    uint32_t extents_pruned_wand = 0;
    uint32_t cache_hits = 0;
    uint32_t candidates_scored = 0;
    uint64_t bytes_read = 0;
};

struct SearchResponse {
    std::vector<SearchHit> hits;
    SearchStats stats;
};

struct CollectionStats {
    std::string name;
    uint32_t dimension = 0;
    Metric metric = Metric::COSINE;
    Quantization quantization = Quantization::FLOAT32;
    uint64_t active_vectors = 0;
    uint64_t deleted_vectors = 0;
    uint64_t wal_pending_records = 0;
    uint32_t num_partitions = 0;
    uint32_t num_extents = 0;
    uint64_t generation = 0;
    uint64_t disk_bytes = 0;
    uint64_t ram_routing_bytes = 0;
};

struct Status {
    int code = 0; // 0 = OK, non-zero = error
    std::string message;
    bool ok() const { return code == 0; }
    static Status OK() { return {0, ""}; }
    static Status Error(int c, std::string msg) { return {c, std::move(msg)}; }
};

} // namespace bitdb
