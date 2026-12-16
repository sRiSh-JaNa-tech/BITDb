#include <iostream>
#include <vector>
#include <string>
#include <random>
#include <thread>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <algorithm>

#include "bitdb/types.hpp"
#include "bitdb/simd.hpp"
#include "bitdb/c_api.h"
#include "json_mini.hpp"
#include "database.hpp"

using namespace bitdb;
namespace fs = std::filesystem;

static int g_passed = 0;
static int g_failed = 0;

#define ASSERT_TRUE(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
            g_failed++; \
            return false; \
        } \
    } while (0)

#define RUN_T(fn) \
    do { \
        std::cout << "[PHASE 2 TEST] " << #fn << "...\n"; \
        if (fn()) { std::cout << "  [PASS] " << #fn << "\n"; g_passed++; } \
        else { std::cerr << "  [FAILED] " << #fn << "\n"; } \
    } while (0)

static fs::path make_temp_dir(const std::string& tag) {
    fs::path p = fs::temp_directory_path() / ("bitdb_p2_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

static std::vector<float> rand_vec(std::mt19937& rng, uint32_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (uint32_t i = 0; i < dim; ++i) v[i] = dist(rng);
    return v;
}

// 1. Multi-collection, arbitrary dimensions, metrics (COSINE/L2/DOT), and FLOAT32/INT8 exact recall
static bool test_arbitrary_dims_metrics_and_recall() {
    auto dir = make_temp_dir("dims_metrics");
    Database db(dir);
    ASSERT_TRUE(db.open().ok(), "db.open failed");

    struct Case { std::string name; uint32_t dim; Metric metric; Quantization quant; };
    std::vector<Case> cases = {
        {"cos_f32_64",  64,  Metric::COSINE, Quantization::FLOAT32},
        {"l2_f32_128",  128, Metric::L2,     Quantization::FLOAT32},
        {"dot_f32_256", 256, Metric::DOT,    Quantization::FLOAT32},
        {"cos_i8_384",  384, Metric::COSINE, Quantization::INT8},
    };

    std::mt19937 rng(42);
    for (const auto& tc : cases) {
        CollectionConfig cfg;
        cfg.name = tc.name;
        cfg.dimension = tc.dim;
        cfg.metric = tc.metric;
        cfg.quantization = tc.quant;
        cfg.initial_partitions = 8;
        cfg.split_threshold_extents = 1;
        cfg.wal_compact_threshold = 0; // manual compact
        ASSERT_TRUE(db.create_collection(cfg).ok(), "create_collection failed");

        auto col = db.get_collection(tc.name);
        ASSERT_TRUE(col != nullptr, "get_collection failed");

        constexpr size_t N = 300;
        std::vector<UpsertRecord> batch;
        std::vector<std::vector<float>> raw_vecs;
        for (size_t i = 0; i < N; ++i) {
            auto v = rand_vec(rng, tc.dim);
            raw_vecs.push_back(v);
            UpsertRecord r;
            r.id = "vec_" + std::to_string(i);
            r.vector = v;
            r.metadata["idx"] = static_cast<int64_t>(i);
            r.metadata["group"] = (i % 2 == 0) ? std::string("even") : std::string("odd");
            batch.push_back(std::move(r));
        }
        ASSERT_TRUE(col->upsert_batch(batch).ok(), "upsert_batch failed");
        ASSERT_TRUE(col->compact(true).ok(), "compact+recalibrate failed");

        // Verify Top-1 matches exact brute-force ground truth after compaction
        auto qv = rand_vec(rng, tc.dim);
        std::vector<float> qn = qv;
        if (tc.metric == Metric::COSINE) simd::normalize_f32(qn.data(), qv.data(), tc.dim);

        float best_score = -1e30f;
        size_t best_idx = 0;
        for (size_t i = 0; i < N; ++i) {
            std::vector<float> vn = raw_vecs[i];
            if (tc.metric == Metric::COSINE) simd::normalize_f32(vn.data(), raw_vecs[i].data(), tc.dim);
            float s = (tc.metric == Metric::L2)
                ? -simd::l2_sq_f32(qn.data(), vn.data(), tc.dim)
                : simd::dot_f32(qn.data(), vn.data(), tc.dim);
            if (s > best_score) { best_score = s; best_idx = i; }
        }

        SearchQuery sq;
        sq.vector = qv;
        sq.top_k = 5;
        auto resp = col->search(sq);
        ASSERT_TRUE(resp.hits.size() == 5, "Expected 5 hits");
        if (tc.quant == Quantization::FLOAT32) {
            ASSERT_TRUE(resp.hits[0].id == "vec_" + std::to_string(best_idx),
                        "FLOAT32 exact top-1 recall mismatch for " + tc.name);
        } else {
            // INT8 top-1 should be within top-5 exact ground truth
            bool found = false;
            for (const auto& h : resp.hits) {
                if (h.id == "vec_" + std::to_string(best_idx)) found = true;
            }
            ASSERT_TRUE(found, "INT8 quantized recall missed true NN in top-5");
        }
    }

    fs::remove_all(dir);
    return true;
}

// 2. Dynamic elastic radix partition splitting (proves scaling beyond static limits)
static bool test_dynamic_partition_splitting() {
    auto dir = make_temp_dir("dyn_split");
    Database db(dir);
    ASSERT_TRUE(db.open().ok(), "db.open failed");

    CollectionConfig cfg;
    cfg.name = "split_col";
    cfg.dimension = 64;
    cfg.metric = Metric::COSINE;
    cfg.quantization = Quantization::FLOAT32;
    cfg.initial_partitions = 4;
    cfg.max_extent_records = 10;      // small extents to force multi-level splits
    cfg.split_threshold_extents = 1;  // split whenever partition > 10 records
    cfg.wal_compact_threshold = 0;
    ASSERT_TRUE(db.create_collection(cfg).ok(), "create_collection failed");

    auto col = db.get_collection("split_col");
    std::mt19937 rng(7);
    std::vector<UpsertRecord> batch;
    for (int i = 0; i < 600; ++i) {
        UpsertRecord r;
        r.id = "p_" + std::to_string(i);
        r.vector = rand_vec(rng, 64);
        batch.push_back(std::move(r));
    }
    ASSERT_TRUE(col->upsert_batch(batch).ok(), "upsert_batch failed");
    ASSERT_TRUE(col->compact(true).ok(), "compact failed");

    auto st = col->stats();
    std::cout << "    [Info] Started with 4 partitions -> dynamically split to " << st.num_partitions
              << " partitions across " << st.num_extents << " extents\n";
    ASSERT_TRUE(st.num_partitions > 16, "Expected dynamic partition splitting > 16");
    ASSERT_TRUE(st.active_vectors == 600, "Active count mismatch");

    fs::remove_all(dir);
    return true;
}

// 3. Metadata filtering ($eq, $ne, $gt, $gte, $lt, $lte, $in, $and, $or, $not) & Hybrid BM25 RRF
static bool test_metadata_filters_and_hybrid_bm25() {
    auto dir = make_temp_dir("filters_hybrid");
    Database db(dir);
    ASSERT_TRUE(db.open().ok(), "db.open failed");

    CollectionConfig cfg;
    cfg.name = "docs";
    cfg.dimension = 16;
    cfg.metric = Metric::COSINE;
    cfg.wal_compact_threshold = 0;
    ASSERT_TRUE(db.create_collection(cfg).ok(), "create_collection failed");
    auto col = db.get_collection("docs");

    std::vector<float> base(16, 0.25f);
    std::vector<UpsertRecord> batch = {
        {"d1", base, {{"tenant", std::string("acme")}, {"year", int64_t(2022)}, {"score", 0.5}}, "nvme ssd columnar extent architecture"},
        {"d2", base, {{"tenant", std::string("acme")}, {"year", int64_t(2025)}, {"score", 0.9}}, "wal crash recovery crc32c mvcc snapshot"},
        {"d3", base, {{"tenant", std::string("globex")}, {"year", int64_t(2025)}, {"score", 0.95}}, "hnsw in memory graph vector search"},
        {"d4", base, {{"tenant", std::string("acme")}, {"year", int64_t(2024)}, {"score", 0.8}}, "bm25 hybrid lexical reciprocal rank fusion"},
    };
    ASSERT_TRUE(col->upsert_batch(batch).ok(), "upsert failed");
    ASSERT_TRUE(col->compact(false).ok(), "compact failed");

    // Complex filter: tenant == acme AND year >= 2024 AND NOT (score < 0.85)
    SearchQuery q;
    q.vector = base;
    q.top_k = 10;
    q.filter = json::parse_filter(R"({"$and":[{"tenant":"acme"},{"year":{"$gte":2024}},{"$not":{"score":{"$lt":0.85}}}]})");
    auto r1 = col->search(q);
    ASSERT_TRUE(r1.hits.size() == 1 && r1.hits[0].id == "d2", "Complex metadata filter mismatch");

    // Hybrid search with BM25 lexical boost (all vectors identical, lexical term must rank d4 #1)
    SearchQuery hq;
    hq.vector = base;
    hq.top_k = 4;
    hq.text_query = "bm25 reciprocal rank fusion";
    hq.hybrid_alpha = 0.3f;
    auto r2 = col->search(hq);
    ASSERT_TRUE(!r2.hits.empty() && r2.hits[0].id == "d4", "Hybrid BM25 failed to rank lexical match #1");

    // Upsert overwrite + delete
    UpsertRecord upd = {"d2", base, {{"tenant", std::string("acme")}, {"year", int64_t(2026)}}, "updated doc"};
    ASSERT_TRUE(col->upsert_batch({upd}).ok(), "update upsert failed");
    ASSERT_TRUE(col->delete_ids({"d1"}).ok(), "delete failed");
    auto got = col->get({"d1", "d2"}, false);
    ASSERT_TRUE(got.size() == 1 && got[0].id == "d2" && got[0].document == "updated doc", "get after update/delete mismatch");

    fs::remove_all(dir);
    return true;
}

// 4. WAL Crash Recovery (simulates abrupt crash leaving torn/corrupt tail bytes in wal.log)
static bool test_wal_crash_recovery() {
    auto dir = make_temp_dir("wal_crash");
    std::vector<float> v1(32, 1.0f), v2(32, -1.0f);

    {
        Database db(dir);
        ASSERT_TRUE(db.open().ok(), "db.open failed");
        CollectionConfig cfg;
        cfg.name = "crash_col";
        cfg.dimension = 32;
        cfg.wal_compact_threshold = 0; // keep in WAL without compacting
        ASSERT_TRUE(db.create_collection(cfg).ok(), "create failed");
        auto col = db.get_collection("crash_col");
        ASSERT_TRUE(col->upsert_batch({{"k1", v1, {}, "first"}, {"k2", v2, {}, "second"}}).ok(), "upsert failed");
    }

    // Corrupt the tail of wal.log to simulate power loss mid-write!
    fs::path wal_path = dir / "collections" / "crash_col" / "wal.log";
    {
        std::ofstream f(wal_path, std::ios::binary | std::ios::app);
        const char garbage[] = "TORN_WRITE_CRASH_BYTES_12345";
        f.write(garbage, sizeof(garbage));
    }

    // Reopen database: must recover k1 & k2 intact and truncate torn tail
    {
        Database db(dir);
        ASSERT_TRUE(db.open().ok(), "reopen after WAL crash failed");
        auto col = db.get_collection("crash_col");
        ASSERT_TRUE(col != nullptr, "collection missing after reopen");
        auto recs = col->get({"k1", "k2"}, true);
        ASSERT_TRUE(recs.size() == 2, "Expected both valid WAL records recovered");
        ASSERT_TRUE(col->stats().active_vectors == 2, "Active count mismatch after WAL recovery");
    }

    fs::remove_all(dir);
    return true;
}

// 5. Multi-threaded MVCC Concurrent Readers + Writers + Compaction Stress Test
static bool test_mvcc_concurrent_stress() {
    auto dir = make_temp_dir("mvcc_stress");
    Database db(dir);
    ASSERT_TRUE(db.open().ok(), "db.open failed");

    CollectionConfig cfg;
    cfg.name = "concurrent";
    cfg.dimension = 32;
    cfg.wal_compact_threshold = 0;
    ASSERT_TRUE(db.create_collection(cfg).ok(), "create failed");
    auto col = db.get_collection("concurrent");

    std::mt19937 init_rng(11);
    std::vector<UpsertRecord> seed;
    for (int i = 0; i < 100; ++i) seed.push_back({"seed_" + std::to_string(i), rand_vec(init_rng, 32), {}, "seed"});
    ASSERT_TRUE(col->upsert_batch(seed).ok(), "seed upsert failed");
    ASSERT_TRUE(col->compact(false).ok(), "seed compact failed");

    std::atomic<bool> stop{false};
    std::atomic<int> read_ops{0};
    std::atomic<bool> had_error{false};

    // 4 concurrent reader threads
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            std::mt19937 trng(100 + t);
            while (!stop.load()) {
                SearchQuery q;
                q.vector = rand_vec(trng, 32);
                q.top_k = 5;
                auto res = col->search(q);
                if (res.hits.empty()) had_error.store(true);
                read_ops.fetch_add(1);
            }
        });
    }

    // Concurrent writers + compaction
    std::thread writer([&]() {
        std::mt19937 wrng(500);
        for (int b = 0; b < 10; ++b) {
            std::vector<UpsertRecord> batch;
            for (int i = 0; i < 20; ++i) {
                batch.push_back({"w_" + std::to_string(b * 20 + i), rand_vec(wrng, 32), {}, "live"});
            }
            if (!col->upsert_batch(batch).ok()) had_error.store(true);
            if (b % 3 == 2) {
                if (!col->compact(false).ok()) had_error.store(true);
            }
        }
        stop.store(true);
    });

    writer.join();
    for (auto& th : readers) th.join();

    std::cout << "    [Info] Completed " << read_ops.load() << " concurrent MVCC reads alongside 200 writes & compactions\n";
    ASSERT_TRUE(!had_error.load(), "Error detected during concurrent MVCC stress test");
    ASSERT_TRUE(col->stats().active_vectors == 300, "Final vector count mismatch after concurrent writes");

    fs::remove_all(dir);
    return true;
}

// 6. C ABI Shared Library & Snapshot Export/Import End-to-End Test
static bool test_c_api_and_snapshots() {
    auto dir = make_temp_dir("c_api");
    auto snap_dir = make_temp_dir("c_api_snap");

    bitdb_db_t* db = bitdb_open(dir.string().c_str());
    ASSERT_TRUE(db != nullptr, "bitdb_open failed");
    ASSERT_TRUE(std::string(bitdb_version()) == "5.0.0", "version mismatch");

    const char* cfg = R"({"name":"prod_col","dimension":4,"metric":"cosine","quantization":"float32"})";
    ASSERT_TRUE(bitdb_create_collection(db, cfg) == BITDB_OK, "bitdb_create_collection failed");

    const char* ids[2] = {"a", "b"};
    float vecs[8] = {1.0f, 0.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f};
    const char* metas[2] = {R"({"tag":"alpha"})", R"({"tag":"beta"})"};
    const char* docs[2] = {"alpha document", "beta document"};
    ASSERT_TRUE(bitdb_upsert_batch(db, "prod_col", 2, ids, vecs, 4, metas, docs) == BITDB_OK, "bitdb_upsert_batch failed");
    ASSERT_TRUE(bitdb_compact(db, "prod_col", 0) == BITDB_OK, "bitdb_compact failed");

    float q[4] = {0.99f, 0.01f, 0.0f, 0.0f};
    char* res_json = bitdb_search_json(db, "prod_col", q, 4, 2, 0, R"({"tag":"alpha"})", nullptr, 0.7f, 1);
    ASSERT_TRUE(res_json != nullptr, "bitdb_search_json returned null");
    std::string res_str(res_json);
    bitdb_free_string(res_json);
    ASSERT_TRUE(res_str.find("\"id\":\"a\"") != std::string::npos, "C API search missing expected id 'a'");
    ASSERT_TRUE(res_str.find("\"id\":\"b\"") == std::string::npos, "C API filter failed to exclude id 'b'");

    // Export snapshot and import into a second collection
    ASSERT_TRUE(bitdb_export_snapshot(db, "prod_col", snap_dir.string().c_str()) == BITDB_OK, "export_snapshot failed");
    ASSERT_TRUE(bitdb_import_snapshot(db, "restored_col", snap_dir.string().c_str()) == BITDB_OK, "import_snapshot failed");

    char* stats_json = bitdb_collection_stats_json(db, "restored_col");
    ASSERT_TRUE(stats_json != nullptr, "restored_col stats null");
    std::string stats_str(stats_json);
    bitdb_free_string(stats_json);
    ASSERT_TRUE(stats_str.find("\"active_vectors\":2") != std::string::npos, "restored_col active_vectors mismatch");

    bitdb_close(db);
    fs::remove_all(dir);
    fs::remove_all(snap_dir);
    return true;
}

// 7. Routing quality: on clustered data, probing a few partitions must find
//    almost all true neighbours while reading a small fraction of extents.
static bool test_routing_recall_with_few_probes() {
    auto dir = make_temp_dir("routing");
    Database db(dir);
    ASSERT_TRUE(db.open().ok(), "db.open failed");

    const uint32_t D = 64, C = 100, N = 20000, Q = 50, K = 10;
    CollectionConfig cfg;
    cfg.name = "route_col";
    cfg.max_extent_records = 64;   // many partitions, like a large collection
    cfg.dimension = D;
    cfg.metric = Metric::COSINE;
    cfg.quantization = Quantization::FLOAT32;
    cfg.wal_compact_threshold = 0;
    ASSERT_TRUE(db.create_collection(cfg).ok(), "create_collection failed");
    auto col = db.get_collection("route_col");

    std::mt19937 rng(11);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    std::vector<std::vector<float>> centers(C);
    for (auto& c : centers) { c = rand_vec(rng, D); simd::normalize_f32(c.data(), c.data(), D); }

    auto sample = [&](uint32_t c) {
        std::vector<float> v(D);
        for (uint32_t d = 0; d < D; ++d) v[d] = centers[c][d] + noise(rng);
        simd::normalize_f32(v.data(), v.data(), D);
        return v;
    };

    std::vector<std::vector<float>> data(N);
    std::vector<UpsertRecord> batch;
    for (uint32_t i = 0; i < N; ++i) {
        data[i] = sample(i % C);
        UpsertRecord r;
        r.id = std::to_string(i);
        r.vector = data[i];
        batch.push_back(std::move(r));
    }
    ASSERT_TRUE(col->upsert_batch(batch).ok(), "upsert_batch failed");
    ASSERT_TRUE(col->compact(true).ok(), "compact failed");
    auto st = col->stats();

    double recall_sum = 0.0, extents_sum = 0.0;
    for (uint32_t qi = 0; qi < Q; ++qi) {
        auto qv = sample(rng() % C);
        std::vector<std::pair<float, uint32_t>> exact(N);
        for (uint32_t i = 0; i < N; ++i) exact[i] = {simd::dot_f32(qv.data(), data[i].data(), D), i};
        std::partial_sort(exact.begin(), exact.begin() + K, exact.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        SearchQuery sq;
        sq.vector = qv;
        sq.top_k = K;
        sq.probes = 4;
        auto resp = col->search(sq);
        uint32_t hit = 0;
        for (const auto& h : resp.hits) {
            for (uint32_t j = 0; j < K; ++j) {
                if (h.id == std::to_string(exact[j].second)) { hit++; break; }
            }
        }
        recall_sum += static_cast<double>(hit) / K;
        extents_sum += resp.stats.extents_read;
    }
    double recall = recall_sum / Q;
    double read_frac = (extents_sum / Q) / std::max<double>(1.0, st.num_extents);
    std::cout << "    [Info] probes=4 over " << st.num_partitions << " partitions: recall@10="
              << recall * 100.0 << "%, extents read=" << read_frac * 100.0 << "% of " << st.num_extents << "\n";
    ASSERT_TRUE(recall >= 0.90, "Recall@10 with 4 probes should be >= 90% on clustered data");
    ASSERT_TRUE(read_frac <= 0.10, "4 probes should read <= 10% of extents");

    fs::remove_all(dir);
    return true;
}

int main() {
    std::cout << "==================================================\n";
    std::cout << "  BitDB Phase 2 Production Storage Engine Tests\n";
    std::cout << "==================================================\n";

    RUN_T(test_arbitrary_dims_metrics_and_recall);
    RUN_T(test_dynamic_partition_splitting);
    RUN_T(test_metadata_filters_and_hybrid_bm25);
    RUN_T(test_wal_crash_recovery);
    RUN_T(test_mvcc_concurrent_stress);
    RUN_T(test_c_api_and_snapshots);
    RUN_T(test_routing_recall_with_few_probes);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}
