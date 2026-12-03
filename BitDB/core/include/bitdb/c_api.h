#ifndef BITDB_C_API_H
#define BITDB_C_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(BITDB_BUILD_SHARED)
    #define BITDB_API __declspec(dllexport)
  #else
    #define BITDB_API __declspec(dllimport)
  #endif
#else
  #define BITDB_API __attribute__((visibility("default")))
#endif

typedef struct bitdb_db_t bitdb_db_t;

// Error codes
#define BITDB_OK               0
#define BITDB_ERR_INVALID_ARG  1
#define BITDB_ERR_NOT_FOUND    2
#define BITDB_ERR_EXISTS       3
#define BITDB_ERR_DIM_MISMATCH 4
#define BITDB_ERR_IO           5
#define BITDB_ERR_CORRUPT      6
#define BITDB_ERR_INTERNAL     7

// Metrics
#define BITDB_METRIC_COSINE    0
#define BITDB_METRIC_DOT       1
#define BITDB_METRIC_L2        2

// Quantization
#define BITDB_QUANT_FLOAT32    0
#define BITDB_QUANT_INT8       1

// Durability
#define BITDB_SYNC_ALWAYS      0
#define BITDB_SYNC_BATCH       1
#define BITDB_SYNC_NONE        2

// Library version string (static, do not free)
BITDB_API const char* bitdb_version(void);

// Last error message for current thread (static thread-local, do not free)
BITDB_API const char* bitdb_last_error(void);

// Free strings returned by bitdb_* JSON APIs
BITDB_API void bitdb_free_string(char* str);

// Database lifecycle
BITDB_API bitdb_db_t* bitdb_open(const char* data_dir);
BITDB_API void bitdb_close(bitdb_db_t* db);

// Collection management
// config_json: {"name":"...", "dimension":384, "metric":"cosine|dot|l2", "quantization":"float32|int8", ...}
BITDB_API int bitdb_create_collection(bitdb_db_t* db, const char* config_json);
BITDB_API int bitdb_delete_collection(bitdb_db_t* db, const char* name);
BITDB_API char* bitdb_list_collections_json(bitdb_db_t* db);
BITDB_API char* bitdb_collection_stats_json(bitdb_db_t* db, const char* name);

// Vector CRUD
// Upsert single vector (metadata_json and document may be NULL)
BITDB_API int bitdb_upsert(
    bitdb_db_t* db,
    const char* collection,
    const char* id,
    const float* vector,
    uint32_t dim,
    const char* metadata_json,
    const char* document
);

// Batch upsert: ids[count], vectors[count * dim], metadata_jsons[count] (nullable), documents[count] (nullable)
BITDB_API int bitdb_upsert_batch(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids,
    const float* vectors,
    uint32_t dim,
    const char* const* metadata_jsons,
    const char* const* documents
);

// Fetch by IDs (returns JSON array of records)
BITDB_API char* bitdb_get_json(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids,
    int include_vectors
);

// Delete by IDs
BITDB_API int bitdb_delete(
    bitdb_db_t* db,
    const char* collection,
    uint32_t count,
    const char* const* ids
);

// Vector + Filtered + Hybrid Search
// filter_json and text_query may be NULL
// Returns JSON object: {"hits":[...], "stats":{...}}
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
);

// Maintenance & Snapshots
BITDB_API int bitdb_compact(bitdb_db_t* db, const char* collection, int recalibrate_hyperplanes);
BITDB_API int bitdb_export_snapshot(bitdb_db_t* db, const char* collection, const char* dest_dir);
BITDB_API int bitdb_import_snapshot(bitdb_db_t* db, const char* collection, const char* src_dir);

#ifdef __cplusplus
}
#endif

#endif // BITDB_C_API_H
