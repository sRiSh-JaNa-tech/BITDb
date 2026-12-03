// ════════════════════════════════════════════════════════════════════════
// c_api.cpp — Stable C ABI Implementation for libbitdb (Shared Library)
// ════════════════════════════════════════════════════════════════════════

#define BITDB_BUILD_SHARED
#include "bitdb/c_api.h"

#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <exception>

#include "json_mini.hpp"
#include "database.hpp"

struct bitdb_db_t {
    std::unique_ptr<bitdb::Database> impl;
};

static thread_local std::string g_last_error;

static void set_error(const std::string& msg) {
    g_last_error = msg;
}

static char* dup_cstr(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

static const char* metric_to_str(bitdb::Metric m) {
    switch (m) {
        case bitdb::Metric::COSINE: return "cosine";
        case bitdb::Metric::DOT:    return "dot";
        case bitdb::Metric::L2:     return "l2";
    }
    return "cosine";
}

static const char* quant_to_str(bitdb::Quantization q) {
    switch (q) {
        case bitdb::Quantization::FLOAT32: return "float32";
        case bitdb::Quantization::INT8:    return "int8";
    }
    return "float32";
}

static std::string serialize_stats(const bitdb::CollectionStats& s) {
    std::ostringstream oss;
    oss << "{"
        << "\"name\":\"" << bitdb::json::escape_string(s.name) << "\","
        << "\"dimension\":" << s.dimension << ","
        << "\"metric\":\"" << metric_to_str(s.metric) << "\","
        << "\"quantization\":\"" << quant_to_str(s.quantization) << "\","
        << "\"active_vectors\":" << s.active_vectors << ","
        << "\"deleted_vectors\":" << s.deleted_vectors << ","
        << "\"wal_pending_records\":" << s.wal_pending_records << ","
        << "\"num_partitions\":" << s.num_partitions << ","
        << "\"num_extents\":" << s.num_extents << ","
        << "\"generation\":" << s.generation << ","
        << "\"disk_bytes\":" << s.disk_bytes << ","
        << "\"ram_routing_bytes\":" << s.ram_routing_bytes
        << "}";
    return oss.str();
}

static std::string serialize_vector(const std::vector<float>& v) {
    std::ostringstream oss;
    oss << "[";
    oss << std::setprecision(7);
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ",";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

extern "C" {

BITDB_API const char* bitdb_version(void) {
    return "5.0.0";
}

BITDB_API const char* bitdb_last_error(void) {
    return g_last_error.c_str();
}

BITDB_API void bitdb_free_string(char* str) {
    std::free(str);
}

BITDB_API bitdb_db_t* bitdb_open(const char* data_dir) {
    try {
        if (!data_dir || !*data_dir) {
            set_error("data_dir cannot be empty");
            return nullptr;
        }
        auto db = std::make_unique<bitdb::Database>(std::filesystem::path(data_dir));
        auto st = db->open();
        if (!st.ok()) {
            set_error(st.message);
            return nullptr;
        }
        auto* handle = new bitdb_db_t();
        handle->impl = std::move(db);
        g_last_error.clear();
        return handle;
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

BITDB_API void bitdb_close(bitdb_db_t* db) {
    delete db;
}

BITDB_API int bitdb_create_collection(bitdb_db_t* db, const char* config_json) {
    try {
        if (!db || !db->impl || !config_json) {
            set_error("Invalid arguments");
            return BITDB_ERR_INVALID_ARG;
        }
        auto root = bitdb::json::parse(config_json);
        if (!root.is_object()) {
            set_error("config_json must be a JSON object");
            return BITDB_ERR_INVALID_ARG;
        }
        const auto& obj = root.as_object();
        bitdb::CollectionConfig cfg;
        auto it = obj.find("name");
        if (it == obj.end() || !it->second.is_string()) {
            set_error("Collection config missing 'name'");
            return BITDB_ERR_INVALID_ARG;
        }
        cfg.name = it->second.as_string();

        if ((it = obj.find("dimension")) != obj.end() && it->second.is_number()) {
            cfg.dimension = static_cast<uint32_t>(it->second.as_int());
        }
        if ((it = obj.find("metric")) != obj.end() && it->second.is_string()) {
            const auto& m = it->second.as_string();
            if (m == "cosine") cfg.metric = bitdb::Metric::COSINE;
            else if (m == "dot" || m == "ip") cfg.metric = bitdb::Metric::DOT;
            else if (m == "l2" || m == "euclidean") cfg.metric = bitdb::Metric::L2;
            else {
                set_error("Unsupported metric: " + m);
                return BITDB_ERR_INVALID_ARG;
            }
        }
        if ((it = obj.find("quantization")) != obj.end() && it->second.is_string()) {
            const auto& q = it->second.as_string();
            if (q == "float32" || q == "fp32" || q == "none") cfg.quantization = bitdb::Quantization::FLOAT32;
            else if (q == "int8" || q == "sq8") cfg.quantization = bitdb::Quantization::INT8;
            else {
                set_error("Unsupported quantization: " + q);
                return BITDB_ERR_INVALID_ARG;
            }
        }
        if ((it = obj.find("sync_mode")) != obj.end() && it->second.is_string()) {
            const auto& s = it->second.as_string();
            if (s == "always") cfg.sync_mode = bitdb::SyncMode::ALWAYS;
            else if (s == "batch") cfg.sync_mode = bitdb::SyncMode::BATCH;
            else if (s == "none") cfg.sync_mode = bitdb::SyncMode::NONE;
        }
        if ((it = obj.find("initial_partitions")) != obj.end() && it->second.is_number()) {
            cfg.initial_partitions = static_cast<uint32_t>(it->second.as_int());
        }
        if ((it = obj.find("split_threshold_extents")) != obj.end() && it->second.is_number()) {
            cfg.split_threshold_extents = static_cast<uint32_t>(it->second.as_int());
        }
        if ((it = obj.find("extent_cache_mb")) != obj.end() && it->second.is_number()) {
            cfg.extent_cache_mb = static_cast<uint32_t>(it->second.as_int());
        }
        if ((it = obj.find("wal_compact_threshold")) != obj.end() && it->second.is_number()) {
            cfg.wal_compact_threshold = static_cast<uint32_t>(it->second.as_int());
        }

        auto st = db->impl->create_collection(cfg);
        if (!st.ok()) {
            set_error(st.message);
            return st.code;
        }
        g_last_error.clear();
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API int bitdb_delete_collection(bitdb_db_t* db, const char* name) {
    try {
        if (!db || !db->impl || !name) return BITDB_ERR_INVALID_ARG;
        auto st = db->impl->delete_collection(name);
        if (!st.ok()) { set_error(st.message); return st.code; }
        g_last_error.clear();
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API char* bitdb_list_collections_json(bitdb_db_t* db) {
    try {
        if (!db || !db->impl) return nullptr;
        auto list = db->impl->list_collections();
        std::string out = "[";
        for (size_t i = 0; i < list.size(); ++i) {
            if (i > 0) out += ",";
            out += serialize_stats(list[i]);
        }
        out += "]";
        return dup_cstr(out);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

BITDB_API char* bitdb_collection_stats_json(bitdb_db_t* db, const char* name) {
    try {
        if (!db || !db->impl || !name) return nullptr;
        auto col = db->impl->get_collection(name);
        if (!col) { set_error("Collection not found"); return nullptr; }
        return dup_cstr(serialize_stats(col->stats()));
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

BITDB_API int bitdb_upsert(
    bitdb_db_t* db,
    const char* collection,
    const char* id,
    const float* vector,
    uint32_t dim,
    const char* metadata_json,
    const char* document
) {
    const char* ids[1] = {id};
    const char* metas[1] = {metadata_json};
    const char* docs[1] = {document};
    return bitdb_upsert_batch(db, collection, 1, ids, vector, dim,
                              metadata_json ? metas : nullptr,
                              document ? docs : nullptr);
}

BITDB_API int bitdb_upsert_batch(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids,
    const float* vectors,
    uint32_t dim,
    const char* const* metadata_jsons,
    const char* const* documents
) {
    try {
        if (!db || !db->impl || !collection || (!ids && count > 0) || (!vectors && count > 0)) {
            set_error("Invalid arguments");
            return BITDB_ERR_INVALID_ARG;
        }
        auto col = db->impl->get_collection(collection);
        if (!col) {
            set_error("Collection not found: " + std::string(collection));
            return BITDB_ERR_NOT_FOUND;
        }
        std::vector<bitdb::UpsertRecord> batch;
        batch.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (!ids[i]) {
                set_error("Null id in batch");
                return BITDB_ERR_INVALID_ARG;
            }
            bitdb::UpsertRecord rec;
            rec.id = ids[i];
            const float* vptr = vectors + static_cast<size_t>(i) * dim;
            rec.vector.assign(vptr, vptr + dim);
            if (metadata_jsons && metadata_jsons[i] && *metadata_jsons[i]) {
                rec.metadata = bitdb::json::parse_metadata(metadata_jsons[i]);
            }
            if (documents && documents[i]) {
                rec.document = documents[i];
            }
            batch.push_back(std::move(rec));
        }
        auto st = col->upsert_batch(batch);
        if (!st.ok()) { set_error(st.message); return st.code; }
        g_last_error.clear();
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API char* bitdb_get_json(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids,
    int include_vectors
) {
    try {
        if (!db || !db->impl || !collection) return nullptr;
        auto col = db->impl->get_collection(collection);
        if (!col) { set_error("Collection not found"); return nullptr; }
        std::vector<std::string> id_vec;
        id_vec.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (ids && ids[i]) id_vec.emplace_back(ids[i]);
        }
        auto recs = col->get(id_vec, include_vectors != 0);
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < recs.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{"
                << "\"id\":\"" << bitdb::json::escape_string(recs[i].id) << "\","
                << "\"metadata\":" << bitdb::json::serialize_metadata(recs[i].metadata) << ","
                << "\"document\":\"" << bitdb::json::escape_string(recs[i].document) << "\"";
            if (include_vectors) {
                oss << ",\"vector\":" << serialize_vector(recs[i].vector);
            }
            oss << "}";
        }
        oss << "]";
        return dup_cstr(oss.str());
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

BITDB_API int bitdb_delete(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids
) {
    try {
        if (!db || !db->impl || !collection) return BITDB_ERR_INVALID_ARG;
        auto col = db->impl->get_collection(collection);
        if (!col) { set_error("Collection not found"); return BITDB_ERR_NOT_FOUND; }
        std::vector<std::string> id_vec;
        id_vec.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (ids && ids[i]) id_vec.emplace_back(ids[i]);
        }
        auto st = col->delete_ids(id_vec);
        if (!st.ok()) { set_error(st.message); return st.code; }
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API char* bitdb_search_json(
    bitdb_db_t* db,
    const char* collection,
    const float* query_vector,
    uint32_t dim,
    uint32_t top_k,
    uint32_t probes,
    const char* filter_json,
    const char* text_query,
    float hybrid_alpha,
    int include_vectors
) {
    try {
        if (!db || !db->impl || !collection || !query_vector) {
            set_error("Invalid search arguments");
            return nullptr;
        }
        auto col = db->impl->get_collection(collection);
        if (!col) { set_error("Collection not found"); return nullptr; }
        if (dim != col->config().dimension) {
            set_error("Query vector dimension mismatch");
            return nullptr;
        }

        bitdb::SearchQuery q;
        q.vector.assign(query_vector, query_vector + dim);
        q.top_k = top_k;
        q.probes = probes;
        if (filter_json && *filter_json) {
            q.filter = bitdb::json::parse_filter(filter_json);
        }
        if (text_query && *text_query) {
            q.text_query = text_query;
            q.hybrid_alpha = hybrid_alpha;
        }
        q.include_vectors = (include_vectors != 0);

        auto resp = col->search(q);
        std::ostringstream oss;
        oss << "{\"hits\":[";
        oss << std::setprecision(7);
        for (size_t i = 0; i < resp.hits.size(); ++i) {
            const auto& h = resp.hits[i];
            if (i > 0) oss << ",";
            oss << "{"
                << "\"id\":\"" << bitdb::json::escape_string(h.id) << "\","
                << "\"score\":" << h.score << ","
                << "\"distance\":" << h.distance << ","
                << "\"metadata\":" << bitdb::json::serialize_metadata(h.metadata) << ","
                << "\"document\":\"" << bitdb::json::escape_string(h.document) << "\"";
            if (include_vectors) {
                oss << ",\"vector\":" << serialize_vector(h.vector);
            }
            oss << "}";
        }
        oss << "],\"stats\":{"
            << "\"total_ms\":" << resp.stats.total_ms << ","
            << "\"io_ms\":" << resp.stats.io_ms << ","
            << "\"partitions_probed\":" << resp.stats.partitions_probed << ","
            << "\"extents_read\":" << resp.stats.extents_read << ","
            << "\"extents_pruned_wand\":" << resp.stats.extents_pruned_wand << ","
            << "\"cache_hits\":" << resp.stats.cache_hits << ","
            << "\"candidates_scored\":" << resp.stats.candidates_scored << ","
            << "\"bytes_read\":" << resp.stats.bytes_read
            << "}}";
        g_last_error.clear();
        return dup_cstr(oss.str());
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

BITDB_API int bitdb_compact(bitdb_db_t* db, const char* collection, int recalibrate_hyperplanes) {
    try {
        if (!db || !db->impl || !collection) return BITDB_ERR_INVALID_ARG;
        auto col = db->impl->get_collection(collection);
        if (!col) { set_error("Collection not found"); return BITDB_ERR_NOT_FOUND; }
        auto st = col->compact(recalibrate_hyperplanes != 0);
        if (!st.ok()) { set_error(st.message); return st.code; }
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API int bitdb_export_snapshot(bitdb_db_t* db, const char* collection, const char* dest_dir) {
    try {
        if (!db || !db->impl || !collection || !dest_dir) return BITDB_ERR_INVALID_ARG;
        auto col = db->impl->get_collection(collection);
        if (!col) { set_error("Collection not found"); return BITDB_ERR_NOT_FOUND; }
        auto st = col->export_snapshot(dest_dir);
        if (!st.ok()) { set_error(st.message); return st.code; }
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

BITDB_API int bitdb_import_snapshot(bitdb_db_t* db, const char* collection, const char* src_dir) {
    try {
        if (!db || !db->impl || !collection || !src_dir) return BITDB_ERR_INVALID_ARG;
        auto st = db->impl->import_snapshot(collection, src_dir);
        if (!st.ok()) { set_error(st.message); return st.code; }
        return BITDB_OK;
    } catch (const std::exception& e) {
        set_error(e.what());
        return BITDB_ERR_INTERNAL;
    }
}

} // extern "C"
