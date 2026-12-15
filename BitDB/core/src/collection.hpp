#pragma once
// ════════════════════════════════════════════════════════════════════════
// collection.hpp — MVCC Snapshot-Isolated Production Collection Engine
//
// Combines:
//  - Durable WAL + crash recovery
//  - Immutable generation snapshots (lock-free concurrent readers via shared_ptr)
//  - Dynamic 128 KB columnar extent store with Cauchy-Schwarz/L2 WAND pruning
//  - Metadata store + Mongo-style filter evaluation
//  - BM25 lexical index + Reciprocal Rank Fusion (RRF) hybrid search
//  - Atomic snapshot export/import for backup & cloud tiering
// ════════════════════════════════════════════════════════════════════════

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <queue>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <algorithm>

#include "bitdb/types.hpp"
#include "bitdb/simd.hpp"
#include "bitdb/crc32.hpp"
#include "bitdb/hyperplanes.hpp"
#include "wal.hpp"
#include "filter_bm25.hpp"
#include "extent_store.hpp"

namespace bitdb {

struct DocMetaRecord {
    uint64_t internal_id = 0;
    std::string external_id;
    MetadataMap metadata;
    std::string document;
    bool deleted = false;
    // Pointer to location in current compacted extent (UINT32_MAX if in memtable)
    uint32_t extent_idx = UINT32_MAX;
    uint32_t slot_idx = UINT32_MAX;
};

struct CollectionManifest {
    static constexpr uint32_t MAGIC = 0x434D414Eu; // "CMAN"
    uint32_t magic = MAGIC;
    uint32_t version = 5;
    uint64_t generation = 0;
    uint64_t next_internal_id = 1;
    uint32_t dimension = 0;
    uint8_t  metric = 0;
    uint8_t  quantization = 0;
    uint8_t  sync_mode = 1;
    uint8_t  reserved = 0;
    uint32_t initial_partitions = 16;
    uint32_t split_threshold_extents = 4;
    uint32_t extent_cache_mb = 32;
    uint32_t wal_compact_threshold = 4096;
    uint32_t crc = 0;
};

// Immutable MVCC snapshot shared across concurrent reader threads
struct CollectionSnapshot {
    uint64_t generation = 0;
    uint64_t active_count = 0;
    uint64_t deleted_count = 0;
    uint64_t wal_pending = 0;

    std::shared_ptr<const ExtentIndex> extent_index;
    std::shared_ptr<const HyperplaneRouter> router;

    // External ID -> internal_id (active only)
    std::unordered_map<std::string, uint64_t> ext_to_int;
    // Internal ID -> metadata/doc/tombstone
    std::unordered_map<uint64_t, DocMetaRecord> records;
    // Uncompacted WAL delta vectors (internal_id -> normalized/raw float vector)
    std::unordered_map<uint64_t, std::vector<float>> memtable_vectors;
    // BM25 lexical index over active documents
    BM25Index bm25;
};

class Collection {
public:
    Collection(std::filesystem::path dir, CollectionConfig cfg)
        : dir_(std::move(dir)), cfg_(std::move(cfg)) {
        cache_ = std::make_shared<ExtentLRUCache>(static_cast<size_t>(cfg_.extent_cache_mb) * 1024ULL * 1024ULL);
    }

    Status open_or_create(bool create_if_missing) {
        std::unique_lock<std::mutex> wlk(write_mu_);
        std::filesystem::create_directories(dir_);

        auto man_path = dir_ / "manifest.bin";
        auto wal_path = dir_ / "wal.log";
        if (!wal_.open(wal_path, cfg_.sync_mode)) {
            return Status::Error(5, "Failed to open WAL file");
        }

        auto snap = std::make_shared<CollectionSnapshot>();
        auto router = std::make_shared<HyperplaneRouter>();

        if (std::filesystem::exists(man_path)) {
            CollectionManifest man{};
            if (!load_manifest(man_path, man)) {
                return Status::Error(6, "Corrupt collection manifest");
            }
            cfg_.dimension = man.dimension;
            cfg_.metric = static_cast<Metric>(man.metric);
            cfg_.quantization = static_cast<Quantization>(man.quantization);
            cfg_.sync_mode = static_cast<SyncMode>(man.sync_mode);
            cfg_.initial_partitions = man.initial_partitions;
            cfg_.split_threshold_extents = man.split_threshold_extents;
            cfg_.extent_cache_mb = man.extent_cache_mb;
            cfg_.wal_compact_threshold = man.wal_compact_threshold;

            next_internal_id_ = man.next_internal_id;
            snap->generation = man.generation;

            auto hp_path = dir_ / "hyperplanes.bin";
            if (!router->load(hp_path.string())) {
                router->init_default(cfg_.dimension);
            }

            if (man.generation > 0) {
                auto ext_idx = std::make_shared<ExtentIndex>();
                ext_idx->cache = cache_;
                auto dir_file = dir_ / ("dir_gen_" + std::to_string(man.generation) + ".bin");
                auto ext_file = dir_ / ("extents_gen_" + std::to_string(man.generation) + ".bin");
                if (!ext_idx->load_directory(dir_file)) {
                    return Status::Error(6, "Corrupt extent directory for generation " + std::to_string(man.generation));
                }
                ext_idx->extent_file = std::make_shared<PositionedFile>();
                if (!ext_idx->extents.empty() && !ext_idx->extent_file->open(ext_file)) {
                    return Status::Error(5, "Missing extent data file for generation " + std::to_string(man.generation));
                }
                snap->extent_index = ext_idx;

                auto meta_file = dir_ / ("meta_gen_" + std::to_string(man.generation) + ".bin");
                if (!load_meta_store(meta_file, *snap)) {
                    return Status::Error(6, "Corrupt metadata store for generation " + std::to_string(man.generation));
                }
            }
        } else if (!create_if_missing) {
            return Status::Error(2, "Collection does not exist");
        } else {
            router->init_default(cfg_.dimension);
            if (!router->save((dir_ / "hyperplanes.bin").string())) {
                return Status::Error(5, "Failed to persist initial hyperplanes");
            }
            if (!save_manifest(man_path, 0, next_internal_id_)) {
                return Status::Error(5, "Failed to save initial collection manifest");
            }
        }

        snap->router = router;

        // Replay durable WAL entries on top of the committed generation
        std::vector<WalEntry> entries;
        uint64_t max_lsn = 0;
        if (!wal_.recover(entries, max_lsn, cfg_.dimension)) {
            return Status::Error(6, "Failed to recover WAL");
        }
        for (const auto& e : entries) {
            apply_mutation_to_snapshot(*snap, e);
        }

        publish_snapshot(snap);
        return Status::OK();
    }

    const CollectionConfig& config() const { return cfg_; }

    Status upsert_batch(const std::vector<UpsertRecord>& batch) {
        if (batch.empty()) return Status::OK();
        for (const auto& rec : batch) {
            if (rec.id.empty()) return Status::Error(1, "Record id cannot be empty");
            if (rec.vector.size() != cfg_.dimension) {
                return Status::Error(4, "Vector dimension mismatch: expected " +
                                        std::to_string(cfg_.dimension) + ", got " +
                                        std::to_string(rec.vector.size()));
            }
        }

        bool should_compact = false;
        {
            std::unique_lock<std::mutex> wlk(write_mu_);
            std::vector<WalEntry> wal_entries;
            wal_entries.reserve(batch.size());
            for (const auto& rec : batch) {
                WalEntry we;
                we.op = WalOp::UPSERT;
                we.lsn = wal_.allocate_lsn();
                we.record = rec;
                if (cfg_.metric == Metric::COSINE) {
                    simd::normalize_f32(we.record.vector.data(), rec.vector.data(), cfg_.dimension);
                }
                wal_entries.push_back(std::move(we));
            }
            if (!wal_.append_batch(wal_entries)) {
                return Status::Error(5, "Failed to append upsert batch to WAL");
            }

            // Copy-on-write snapshot update (readers stay lock-free on old snapshot until pointer swap)
            auto next = clone_snapshot(current_snapshot());
            for (const auto& we : wal_entries) {
                apply_mutation_to_snapshot(*next, we);
            }
            should_compact = (cfg_.wal_compact_threshold > 0 && next->wal_pending >= cfg_.wal_compact_threshold);
            publish_snapshot(next);
        }

        if (should_compact) {
            return compact(false);
        }
        return Status::OK();
    }

    Status delete_ids(const std::vector<std::string>& ids) {
        if (ids.empty()) return Status::OK();
        std::unique_lock<std::mutex> wlk(write_mu_);

        std::vector<WalEntry> wal_entries;
        wal_entries.reserve(ids.size());
        for (const auto& id : ids) {
            WalEntry we;
            we.op = WalOp::DELETE_ID;
            we.lsn = wal_.allocate_lsn();
            we.record.id = id;
            wal_entries.push_back(std::move(we));
        }
        if (!wal_.append_batch(wal_entries)) {
            return Status::Error(5, "Failed to append deletes to WAL");
        }

        auto next = clone_snapshot(current_snapshot());
        for (const auto& we : wal_entries) {
            apply_mutation_to_snapshot(*next, we);
        }
        publish_snapshot(next);
        return Status::OK();
    }

    std::vector<StoredRecord> get(const std::vector<std::string>& ids, bool include_vectors) const {
        auto snap = current_snapshot();
        std::vector<StoredRecord> out;
        out.reserve(ids.size());
        std::vector<float> tmp_vec(cfg_.dimension);

        for (const auto& ext_id : ids) {
            auto it = snap->ext_to_int.find(ext_id);
            if (it == snap->ext_to_int.end()) continue;
            auto rit = snap->records.find(it->second);
            if (rit == snap->records.end() || rit->second.deleted) continue;

            StoredRecord sr;
            sr.id = rit->second.external_id;
            sr.metadata = rit->second.metadata;
            sr.document = rit->second.document;
            if (include_vectors) {
                auto mit = snap->memtable_vectors.find(it->second);
                if (mit != snap->memtable_vectors.end()) {
                    sr.vector = mit->second;
                } else if (snap->extent_index && rit->second.extent_idx != UINT32_MAX) {
                    bool ch = false, ok = false;
                    auto blk = snap->extent_index->read_extent(rit->second.extent_idx, ch, ok);
                    if (blk && ok) {
                        snap->extent_index->decode_vector(blk->data(), snap->extent_index->extent_capacity,
                                                          rit->second.slot_idx, tmp_vec.data());
                        sr.vector = tmp_vec;
                    }
                }
            }
            out.push_back(std::move(sr));
        }
        return out;
    }

    // Lock-free concurrent MVCC search (Vector + Metadata Filter + WAND + Optional Hybrid BM25 RRF)
    SearchResponse search(const SearchQuery& q) const {
        auto t0 = std::chrono::high_resolution_clock::now();
        SearchResponse resp;
        if (q.vector.size() != cfg_.dimension || q.top_k == 0) return resp;

        auto snap = current_snapshot();
        if (snap->active_count == 0) return resp;

        // Prepare query vector
        std::vector<float> qvec = q.vector;
        if (cfg_.metric == Metric::COSINE) {
            simd::normalize_f32(qvec.data(), q.vector.data(), cfg_.dimension);
        }
        float q_norm = simd::norm_f32(qvec.data(), cfg_.dimension);

        std::vector<int8_t> q_i8;
        float q_i8_scale = 1.0f;
        if (cfg_.quantization == Quantization::INT8) {
            q_i8.resize(cfg_.dimension);
            q_i8_scale = simd::quantize_f32_to_i8(qvec.data(), q_i8.data(), cfg_.dimension);
        }

        // Pre-compute filter allow-list if metadata filter is provided
        std::unique_ptr<std::unordered_set<uint64_t>> allowed;
        if (q.filter.has_value()) {
            allowed = std::make_unique<std::unordered_set<uint64_t>>();
            for (const auto& [iid, rec] : snap->records) {
                if (rec.deleted) continue;
                if (evaluate_filter(*q.filter, rec.metadata)) {
                    allowed->insert(iid);
                }
            }
            if (allowed->empty()) return resp;
        }

        const bool is_hybrid = !q.text_query.empty();
        const uint32_t candidate_k = is_hybrid ? std::max(q.top_k * 5u, 50u) : q.top_k;

        struct ScoredCand {
            float score;
            uint64_t internal_id;
            bool operator>(const ScoredCand& o) const { return score > o.score; }
        };
        std::priority_queue<ScoredCand, std::vector<ScoredCand>, std::greater<ScoredCand>> min_heap;

        auto push_candidate = [&](uint64_t iid, float score) {
            resp.stats.candidates_scored++;
            if (min_heap.size() < candidate_k) {
                min_heap.push({score, iid});
            } else if (score > min_heap.top().score) {
                min_heap.pop();
                min_heap.push({score, iid});
            }
        };

        // 1. Scan uncompacted WAL memtable (always 100% exact, fast in-RAM)
        for (const auto& [iid, vec] : snap->memtable_vectors) {
            auto rit = snap->records.find(iid);
            if (rit == snap->records.end() || rit->second.deleted) continue;
            if (allowed && allowed->find(iid) == allowed->end()) continue;
            float s = (cfg_.metric == Metric::L2)
                ? -simd::l2_sq_f32(qvec.data(), vec.data(), cfg_.dimension)
                : simd::dot_f32(qvec.data(), vec.data(), cfg_.dimension);
            push_candidate(iid, s);
        }

        // 2. Probe compacted 128 KB columnar extents with Cauchy-Schwarz / L2 Triangle WAND pruning
        auto tio0 = std::chrono::high_resolution_clock::now();
        if (snap->extent_index && !snap->extent_index->partitions.empty() && snap->router) {
            const auto& eidx = *snap->extent_index;

            struct PartRank {
                uint32_t part_idx;
                float rank_score;
                float upper_bound;
            };
            std::vector<PartRank> ranked;
            ranked.reserve(eidx.partitions.size());

            for (uint32_t pi = 0; pi < eidx.partitions.size(); ++pi) {
                const auto& p = eidx.partitions[pi];
                if (p.extent_indices.empty()) continue;

                float c_score = 0.0f;
                float bound = 0.0f;
                if (cfg_.metric == Metric::L2) {
                    float d_qc = std::sqrt(std::max(0.0f, simd::l2_sq_f32(qvec.data(), p.centroid.data(), cfg_.dimension)));
                    float min_d = std::max(0.0f, d_qc - p.max_radius);
                    bound = -(min_d * min_d);
                    c_score = -d_qc;
                } else {
                    float q_dot_c = simd::dot_f32(qvec.data(), p.centroid.data(), cfg_.dimension);
                    bound = q_dot_c + q_norm * p.max_radius;
                    c_score = q_dot_c;
                }
                // Rank partitions by how close their centroid is to the query
                float rank_score = c_score;
                ranked.push_back({pi, rank_score, bound});
            }

            std::sort(ranked.begin(), ranked.end(), [](const PartRank& a, const PartRank& b) {
                return a.rank_score > b.rank_score;
            });

            // Default probe budget (probes == 0):
            //  - filtered queries, or small collections (<= 32 partitions): probe all
            //    partitions, so results are exact.
            //  - otherwise: probe the nearest max(32, partitions / 10) partitions.
            //    Partitions are k-means clusters, so this keeps recall high while
            //    reading a small fraction of the extents.
            uint32_t max_probes = q.probes;
            const uint32_t total_parts = static_cast<uint32_t>(ranked.size());
            if (max_probes == 0) {
                if (allowed || total_parts <= 32) {
                    max_probes = total_parts;
                } else {
                    max_probes = std::min<uint32_t>(total_parts, std::max<uint32_t>(32, total_parts / 10));
                }
            } else {
                max_probes = std::min<uint32_t>(max_probes, static_cast<uint32_t>(ranked.size()));
            }

            for (uint32_t ri = 0; ri < max_probes; ++ri) {
                const auto& pr = ranked[ri];
                const auto& part = eidx.partitions[pr.part_idx];
                resp.stats.partitions_probed++;

                // Partition-level WAND early pruning
                if (min_heap.size() == candidate_k && (pr.upper_bound + 1e-4f) < min_heap.top().score) {
                    resp.stats.extents_pruned_wand += static_cast<uint32_t>(part.extent_indices.size());
                    continue;
                }

                for (uint32_t ext_idx : part.extent_indices) {
                    const auto& em = eidx.extents[ext_idx];
                    float ext_bound = 0.0f;
                    if (cfg_.metric == Metric::L2) {
                        float d_qc = std::sqrt(std::max(0.0f, simd::l2_sq_f32(qvec.data(), em.centroid.data(), cfg_.dimension)));
                        float min_d = std::max(0.0f, d_qc - em.max_radius);
                        ext_bound = -(min_d * min_d);
                    } else {
                        float q_dot_c = simd::dot_f32(qvec.data(), em.centroid.data(), cfg_.dimension);
                        ext_bound = q_dot_c + q_norm * em.max_radius;
                    }

                    // Extent-level WAND pruning (zero SSD read!)
                    if (min_heap.size() == candidate_k && (ext_bound + 1e-4f) < min_heap.top().score) {
                        resp.stats.extents_pruned_wand++;
                        continue;
                    }

                    bool cache_hit = false, crc_ok = false;
                    auto blk = eidx.read_extent(ext_idx, cache_hit, crc_ok);
                    if (!blk || !crc_ok) continue;

                    resp.stats.extents_read++;
                    if (cache_hit) resp.stats.cache_hits++;
                    else resp.stats.bytes_read += em.block_bytes;

                    for (uint32_t slot = 0; slot < em.record_count; ++slot) {
                        // Score first: the vector is already in the block, while the
                        // record/filter lookups are hash-table probes. Only candidates
                        // that would actually enter the top-k pay for those lookups.
                        float s = eidx.score_slot(blk->data(), eidx.extent_capacity, slot,
                                                  qvec.data(), q_i8.empty() ? nullptr : q_i8.data(), q_i8_scale);
                        if (min_heap.size() == candidate_k && !(s > min_heap.top().score)) continue;

                        uint64_t iid = eidx.slot_internal_id(blk->data(), eidx.extent_capacity, slot);
                        auto rit = snap->records.find(iid);
                        if (rit == snap->records.end() || rit->second.deleted) continue;
                        if (allowed && allowed->find(iid) == allowed->end()) continue;
                        push_candidate(iid, s);
                    }
                }
            }
        }
        auto tio1 = std::chrono::high_resolution_clock::now();
        resp.stats.io_ms = std::chrono::duration<double, std::milli>(tio1 - tio0).count();

        // Extract dense top candidates
        std::vector<ScoredCand> dense_hits;
        while (!min_heap.empty()) {
            dense_hits.push_back(min_heap.top());
            min_heap.pop();
        }
        std::reverse(dense_hits.begin(), dense_hits.end());

        // Optional Hybrid BM25 + Dense Reciprocal Rank Fusion (RRF)
        std::vector<std::pair<uint64_t, float>> final_ranked;
        if (is_hybrid) {
            constexpr float RRF_K = 60.0f;
            float alpha = std::clamp(q.hybrid_alpha, 0.0f, 1.0f);
            std::unordered_map<uint64_t, float> rrf_scores;
            for (size_t rank = 0; rank < dense_hits.size(); ++rank) {
                rrf_scores[dense_hits[rank].internal_id] += alpha / (RRF_K + static_cast<float>(rank + 1));
            }
            auto lex_hits = snap->bm25.search(q.text_query, allowed.get(), candidate_k);
            for (size_t rank = 0; rank < lex_hits.size(); ++rank) {
                rrf_scores[lex_hits[rank].first] += (1.0f - alpha) / (RRF_K + static_cast<float>(rank + 1));
            }
            final_ranked.assign(rrf_scores.begin(), rrf_scores.end());
            std::sort(final_ranked.begin(), final_ranked.end(), [](const auto& a, const auto& b) {
                return a.second > b.second;
            });
            if (final_ranked.size() > q.top_k) final_ranked.resize(q.top_k);
        } else {
            final_ranked.reserve(dense_hits.size());
            for (const auto& c : dense_hits) final_ranked.push_back({c.internal_id, c.score});
        }

        // Materialize response hits
        std::vector<float> tmp_vec(cfg_.dimension);
        resp.hits.reserve(final_ranked.size());
        for (const auto& [iid, score] : final_ranked) {
            auto rit = snap->records.find(iid);
            if (rit == snap->records.end()) continue;
            SearchHit hit;
            hit.id = rit->second.external_id;
            hit.score = score;
            if (is_hybrid) {
                hit.distance = 1.0f - score;
            } else if (cfg_.metric == Metric::COSINE) {
                hit.distance = 1.0f - score;
            } else if (cfg_.metric == Metric::L2) {
                hit.distance = -score;
            } else {
                hit.distance = -score;
            }
            if (q.include_metadata) hit.metadata = rit->second.metadata;
            if (q.include_documents) hit.document = rit->second.document;
            if (q.include_vectors) {
                auto mit = snap->memtable_vectors.find(iid);
                if (mit != snap->memtable_vectors.end()) {
                    hit.vector = mit->second;
                } else if (snap->extent_index && rit->second.extent_idx != UINT32_MAX) {
                    bool ch = false, ok = false;
                    auto blk = snap->extent_index->read_extent(rit->second.extent_idx, ch, ok);
                    if (blk && ok) {
                        snap->extent_index->decode_vector(blk->data(), snap->extent_index->extent_capacity,
                                                          rit->second.slot_idx, tmp_vec.data());
                        hit.vector = tmp_vec;
                    }
                }
            }
            resp.hits.push_back(std::move(hit));
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        resp.stats.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return resp;
    }

    // Compact WAL + existing extents into a fresh, dynamically split 128 KB columnar extent generation
    Status compact(bool recalibrate_hyperplanes = false) {
        std::unique_lock<std::mutex> wlk(write_mu_);
        auto snap = current_snapshot();

        // Gather all active vectors from old extents + memtable
        std::vector<uint64_t> active_ids;
        std::vector<std::vector<float>> active_vecs;
        active_ids.reserve(snap->active_count);
        active_vecs.reserve(snap->active_count);

        std::vector<float> tmp(cfg_.dimension);
        for (const auto& [ext_id, iid] : snap->ext_to_int) {
            auto rit = snap->records.find(iid);
            if (rit == snap->records.end() || rit->second.deleted) continue;

            auto mit = snap->memtable_vectors.find(iid);
            if (mit != snap->memtable_vectors.end()) {
                active_ids.push_back(iid);
                active_vecs.push_back(mit->second);
            } else if (snap->extent_index && rit->second.extent_idx != UINT32_MAX) {
                bool ch = false, ok = false;
                auto blk = snap->extent_index->read_extent(rit->second.extent_idx, ch, ok);
                if (blk && ok) {
                    snap->extent_index->decode_vector(blk->data(), snap->extent_index->extent_capacity,
                                                      rit->second.slot_idx, tmp.data());
                    active_ids.push_back(iid);
                    active_vecs.push_back(tmp);
                }
            }
        }

        auto next_router = std::make_shared<HyperplaneRouter>(*snap->router);
        if (recalibrate_hyperplanes && active_vecs.size() >= 32) {
            std::vector<const float*> sample_ptrs;
            size_t step = std::max<size_t>(1, active_vecs.size() / 4096);
            for (size_t i = 0; i < active_vecs.size(); i += step) {
                sample_ptrs.push_back(active_vecs[i].data());
            }
            next_router->calibrate(sample_ptrs, cfg_.dimension, 32);
            auto hp_tmp = dir_ / "hyperplanes.bin.tmp";
            if (!next_router->save(hp_tmp.string()) || !atomic_replace_durable(hp_tmp, dir_ / "hyperplanes.bin")) {
                return Status::Error(5, "Failed to save recalibrated hyperplanes");
            }
        }

        uint64_t new_gen = snap->generation + 1;
        std::vector<CompactItem> items;
        items.reserve(active_ids.size());
        for (size_t i = 0; i < active_ids.size(); ++i) {
            items.push_back({active_ids[i], next_router->signature(active_vecs[i].data()), active_vecs[i].data()});
        }

        std::shared_ptr<ExtentIndex> new_ext_idx;
        if (!build_extent_generation(dir_, new_gen, cfg_, *next_router, items, cache_, new_ext_idx)) {
            return Status::Error(5, "Failed to write compacted extent generation");
        }

        // Build clean next snapshot (tombstones & memtable cleared!)
        auto next_snap = std::make_shared<CollectionSnapshot>();
        next_snap->generation = new_gen;
        next_snap->extent_index = new_ext_idx;
        next_snap->router = next_router;
        next_snap->wal_pending = 0;
        next_snap->deleted_count = 0;

        // Map internal_id -> (extent_idx, slot_idx) from freshly written extents
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> loc_map;
        loc_map.reserve(active_ids.size());
        for (uint32_t ei = 0; ei < new_ext_idx->extents.size(); ++ei) {
            bool ch = false, ok = false;
            auto blk = new_ext_idx->read_extent(ei, ch, ok);
            if (!blk || !ok) continue;
            uint32_t rc = new_ext_idx->extents[ei].record_count;
            for (uint32_t s = 0; s < rc; ++s) {
                uint64_t iid = new_ext_idx->slot_internal_id(blk->data(), new_ext_idx->extent_capacity, s);
                loc_map[iid] = {ei, s};
            }
        }

        for (uint64_t iid : active_ids) {
            auto rit = snap->records.find(iid);
            if (rit == snap->records.end() || rit->second.deleted) continue;
            DocMetaRecord copy = rit->second;
            auto lit = loc_map.find(iid);
            if (lit != loc_map.end()) {
                copy.extent_idx = lit->second.first;
                copy.slot_idx = lit->second.second;
            }
            next_snap->ext_to_int[copy.external_id] = iid;
            if (!copy.document.empty()) {
                next_snap->bm25.index_doc(iid, copy.document);
            }
            next_snap->records[iid] = std::move(copy);
        }
        next_snap->active_count = next_snap->ext_to_int.size();

        auto meta_path = dir_ / ("meta_gen_" + std::to_string(new_gen) + ".bin");
        if (!save_meta_store(meta_path, *next_snap)) {
            return Status::Error(5, "Failed to persist metadata store");
        }

        // Atomic commit point: manifest points to new generation, then WAL is truncated
        if (!save_manifest(dir_ / "manifest.bin", new_gen, next_internal_id_)) {
            return Status::Error(5, "Failed to commit generation manifest");
        }
        wal_.truncate();

        uint64_t old_gen = snap->generation;
        publish_snapshot(next_snap);

        // Best-effort cleanup of previous generation files (readers holding old snapshot still keep open handles)
        if (old_gen > 0) {
            std::error_code ec;
            std::filesystem::remove(dir_ / ("dir_gen_" + std::to_string(old_gen) + ".bin"), ec);
            std::filesystem::remove(dir_ / ("meta_gen_" + std::to_string(old_gen) + ".bin"), ec);
            std::filesystem::remove(dir_ / ("extents_gen_" + std::to_string(old_gen) + ".bin"), ec);
        }
        return Status::OK();
    }

    // Export a self-contained consistent snapshot (for backup / PITR / object-store tiering)
    Status export_snapshot(const std::filesystem::path& dest_dir) {
        auto st = compact(false);
        if (!st.ok()) return st;
        std::unique_lock<std::mutex> wlk(write_mu_);
        std::error_code ec;
        std::filesystem::create_directories(dest_dir, ec);
        if (ec) return Status::Error(5, "Cannot create snapshot destination directory");

        auto snap = current_snapshot();
        std::vector<std::string> files = {
            "manifest.bin",
            "hyperplanes.bin",
            "dir_gen_" + std::to_string(snap->generation) + ".bin",
            "meta_gen_" + std::to_string(snap->generation) + ".bin",
            "extents_gen_" + std::to_string(snap->generation) + ".bin"
        };
        for (const auto& f : files) {
            auto src = dir_ / f;
            if (std::filesystem::exists(src)) {
                std::filesystem::copy_file(src, dest_dir / f, std::filesystem::copy_options::overwrite_existing, ec);
                if (ec) return Status::Error(5, "Failed copying snapshot file: " + f);
            }
        }
        return Status::OK();
    }

    CollectionStats stats() const {
        auto snap = current_snapshot();
        CollectionStats s;
        s.name = cfg_.name;
        s.dimension = cfg_.dimension;
        s.metric = cfg_.metric;
        s.quantization = cfg_.quantization;
        s.active_vectors = snap->active_count;
        s.deleted_vectors = snap->deleted_count;
        s.wal_pending_records = snap->wal_pending;
        s.generation = snap->generation;
        if (snap->extent_index) {
            s.num_partitions = static_cast<uint32_t>(snap->extent_index->partitions.size());
            s.num_extents = static_cast<uint32_t>(snap->extent_index->extents.size());
            s.ram_routing_bytes = snap->extent_index->ram_routing_bytes();
        }
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (entry.is_regular_file(ec)) s.disk_bytes += entry.file_size(ec);
        }
        return s;
    }

    const std::filesystem::path& directory() const { return dir_; }

private:
    std::filesystem::path dir_;
    CollectionConfig cfg_;
    WriteAheadLog wal_;
    std::shared_ptr<ExtentLRUCache> cache_;
    uint64_t next_internal_id_ = 1;

    mutable std::shared_mutex snap_mu_;
    std::shared_ptr<const CollectionSnapshot> snapshot_;
    std::mutex write_mu_;

    std::shared_ptr<const CollectionSnapshot> current_snapshot() const {
        std::shared_lock<std::shared_mutex> lk(snap_mu_);
        return snapshot_;
    }

    void publish_snapshot(std::shared_ptr<const CollectionSnapshot> s) {
        std::unique_lock<std::shared_mutex> lk(snap_mu_);
        snapshot_ = std::move(s);
    }

    static std::shared_ptr<CollectionSnapshot> clone_snapshot(const std::shared_ptr<const CollectionSnapshot>& src) {
        return std::make_shared<CollectionSnapshot>(*src);
    }

    void apply_mutation_to_snapshot(CollectionSnapshot& snap, const WalEntry& entry) {
        if (entry.op == WalOp::UPSERT) {
            // Tombstone previous version if updating an existing external ID
            auto prev = snap.ext_to_int.find(entry.record.id);
            if (prev != snap.ext_to_int.end()) {
                uint64_t old_iid = prev->second;
                auto rit = snap.records.find(old_iid);
                if (rit != snap.records.end() && !rit->second.deleted) {
                    rit->second.deleted = true;
                    snap.deleted_count++;
                    snap.bm25.remove_doc(old_iid);
                    snap.memtable_vectors.erase(old_iid);
                }
            }
            uint64_t iid = next_internal_id_++;
            DocMetaRecord rec;
            rec.internal_id = iid;
            rec.external_id = entry.record.id;
            rec.metadata = entry.record.metadata;
            rec.document = entry.record.document;
            rec.deleted = false;
            rec.extent_idx = UINT32_MAX;
            rec.slot_idx = UINT32_MAX;

            snap.ext_to_int[entry.record.id] = iid;
            snap.records[iid] = std::move(rec);
            snap.memtable_vectors[iid] = entry.record.vector;
            if (!entry.record.document.empty()) {
                snap.bm25.index_doc(iid, entry.record.document);
            }
            snap.active_count = snap.ext_to_int.size();
            snap.wal_pending++;
        } else if (entry.op == WalOp::DELETE_ID) {
            auto prev = snap.ext_to_int.find(entry.record.id);
            if (prev != snap.ext_to_int.end()) {
                uint64_t old_iid = prev->second;
                auto rit = snap.records.find(old_iid);
                if (rit != snap.records.end() && !rit->second.deleted) {
                    rit->second.deleted = true;
                    snap.deleted_count++;
                    snap.bm25.remove_doc(old_iid);
                    snap.memtable_vectors.erase(old_iid);
                }
                snap.ext_to_int.erase(prev);
                snap.active_count = snap.ext_to_int.size();
            }
            snap.wal_pending++;
        }
    }

    bool save_manifest(const std::filesystem::path& path, uint64_t gen, uint64_t next_id) const {
        CollectionManifest m{};
        m.generation = gen;
        m.next_internal_id = next_id;
        m.dimension = cfg_.dimension;
        m.metric = static_cast<uint8_t>(cfg_.metric);
        m.quantization = static_cast<uint8_t>(cfg_.quantization);
        m.sync_mode = static_cast<uint8_t>(cfg_.sync_mode);
        m.initial_partitions = cfg_.initial_partitions;
        m.split_threshold_extents = cfg_.split_threshold_extents;
        m.extent_cache_mb = cfg_.extent_cache_mb;
        m.wal_compact_threshold = cfg_.wal_compact_threshold;
        m.crc = crc32c(&m, offsetof(CollectionManifest, crc));

        auto tmp = path; tmp += ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(reinterpret_cast<const char*>(&m), sizeof(m));
        out.flush();
        bool ok = out.good();
        out.close();
        return ok && atomic_replace_durable(tmp, path);
    }

    static bool load_manifest(const std::filesystem::path& path, CollectionManifest& out) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        in.read(reinterpret_cast<char*>(&out), sizeof(out));
        if (!in || static_cast<size_t>(in.gcount()) != sizeof(out)) return false;
        if (out.magic != CollectionManifest::MAGIC || out.version != 5) return false;
        uint32_t expected = crc32c(&out, offsetof(CollectionManifest, crc));
        return expected == out.crc;
    }

    static bool save_meta_store(const std::filesystem::path& path, const CollectionSnapshot& snap) {
        ByteWriter w;
        w.write_u32(0x4D455435u); // "MET5"
        w.write_u32(static_cast<uint32_t>(snap.records.size()));
        for (const auto& [iid, rec] : snap.records) {
            if (rec.deleted) continue;
            w.write_u64(rec.internal_id);
            w.write_string(rec.external_id);
            w.write_u32(rec.extent_idx);
            w.write_u32(rec.slot_idx);
            w.write_metadata(rec.metadata);
            w.write_string(rec.document);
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
        return ok && atomic_replace_durable(tmp, path);
    }

    static bool load_meta_store(const std::filesystem::path& path, CollectionSnapshot& snap) {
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
        uint32_t magic = 0, count = 0;
        if (!r.read_u32(magic) || magic != 0x4D455435u || !r.read_u32(count)) return false;
        for (uint32_t i = 0; i < count; ++i) {
            DocMetaRecord rec;
            if (!r.read_u64(rec.internal_id) || !r.read_string(rec.external_id) ||
                !r.read_u32(rec.extent_idx) || !r.read_u32(rec.slot_idx) ||
                !r.read_metadata(rec.metadata) || !r.read_string(rec.document)) {
                return false;
            }
            rec.deleted = false;
            snap.ext_to_int[rec.external_id] = rec.internal_id;
            if (!rec.document.empty()) snap.bm25.index_doc(rec.internal_id, rec.document);
            snap.records[rec.internal_id] = std::move(rec);
        }
        snap.active_count = snap.ext_to_int.size();
        return true;
    }
};

} // namespace bitdb
