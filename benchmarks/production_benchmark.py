"""Reproducible Production Benchmark Harness for BitDB v5.0 (libbitdb).

Zero hardcoded metrics: computes exact float32 ground truth via NumPy BLAS and
measures real ingestion throughput, compaction time, Recall@K, QPS, p50/p95/p99
latencies (unfiltered & metadata-filtered), WAND pruning, and disk/RAM footprint.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bitdb_sdk import PersistentClient


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def generate_clustered_corpus(
    num_vectors: int,
    dim: int,
    num_clusters: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """Generates realistic anisotropic clustered embeddings on the unit hypersphere."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(num_clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12

    assignments = rng.integers(0, num_clusters, size=num_vectors)
    noise = rng.normal(0.0, 0.25, size=(num_vectors, dim)).astype(np.float32)
    vecs = centers[assignments] + noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return np.ascontiguousarray(vecs, dtype=np.float32)


def run_benchmark(
    num_vectors: int = 10_000,
    dim: int = 384,
    num_queries: int = 100,
    top_k: int = 10,
    quantization: str = "float32",
    metric: str = "cosine",
    probes: int = 0,
    batch_size: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    corpus = generate_clustered_corpus(num_vectors, dim, seed=seed)
    rng = np.random.default_rng(seed + 1)
    q_indices = rng.integers(0, num_vectors, size=num_queries)
    queries = corpus[q_indices] + rng.normal(0.0, 0.05, size=(num_queries, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12

    # Exact float32 ground truth via BLAS matrix multiply
    scores_matrix = queries @ corpus.T
    gt_top_k = [set(np.argsort(-scores_matrix[i])[:top_k].tolist()) for i in range(num_queries)]

    with tempfile.TemporaryDirectory(prefix="bitdb_bench_") as tmp:
        with PersistentClient(Path(tmp)) as client:
            col = client.create_collection(
                name="bench",
                dimension=dim,
                metric=metric,
                quantization=quantization,
                sync_mode="batch",
                initial_partitions=16,
                split_threshold_extents=2,
                wal_compact_threshold=0,
            )

            # 1. Ingestion throughput
            t_ing0 = time.perf_counter()
            for start in range(0, num_vectors, batch_size):
                end = min(start + batch_size, num_vectors)
                ids = [str(i) for i in range(start, end)]
                metas = [{"tenant": f"t{i % 10}", "bucket": i % 100} for i in range(start, end)]
                col.upsert(ids=ids, embeddings=corpus[start:end], metadatas=metas)
            ingest_sec = time.perf_counter() - t_ing0

            # 2. Compaction + online hyperplane calibration
            t_cmp0 = time.perf_counter()
            col.compact(recalibrate_hyperplanes=True)
            compact_sec = time.perf_counter() - t_cmp0
            stats = col.stats()

            # Warmup
            for i in range(min(10, num_queries)):
                col.query(query_embedding=queries[i], top_k=top_k, probes=probes)

            # 3. Unfiltered query benchmark
            lats_ms: List[float] = []
            recalls: List[float] = []
            wand_pruned = 0
            extents_read = 0
            cache_hits = 0

            t_q0 = time.perf_counter()
            for i in range(num_queries):
                t0 = time.perf_counter()
                res = col.query(query_embedding=queries[i], top_k=top_k, probes=probes)
                lats_ms.append((time.perf_counter() - t0) * 1000.0)
                retrieved = {int(h["id"]) for h in res["hits"]}
                recalls.append(len(retrieved & gt_top_k[i]) / float(top_k))
                st = res["stats"]
                wand_pruned += int(st["extents_pruned_wand"])
                extents_read += int(st["extents_read"])
                cache_hits += int(st["cache_hits"])
            total_q_sec = time.perf_counter() - t_q0

            # 4. Filtered query benchmark (10% selectivity: tenant == t0)
            filt_lats_ms: List[float] = []
            for i in range(min(50, num_queries)):
                t0 = time.perf_counter()
                res = col.query(
                    query_embedding=queries[i],
                    top_k=top_k,
                    probes=probes,
                    where={"tenant": "t0"},
                )
                filt_lats_ms.append((time.perf_counter() - t0) * 1000.0)
                assert all(h["metadata"]["tenant"] == "t0" for h in res["hits"])

            total_ext_checks = wand_pruned + extents_read
            report = {
                "config": {
                    "num_vectors": num_vectors,
                    "dimension": dim,
                    "num_queries": num_queries,
                    "top_k": top_k,
                    "quantization": quantization,
                    "metric": metric,
                    "probes": probes,
                },
                "ingestion": {
                    "total_sec": round(ingest_sec, 4),
                    "vectors_per_sec": round(num_vectors / max(ingest_sec, 1e-9), 1),
                    "compact_recalibrate_sec": round(compact_sec, 4),
                },
                "storage": {
                    "active_vectors": stats["active_vectors"],
                    "num_partitions": stats["num_partitions"],
                    "num_extents": stats["num_extents"],
                    "disk_mb": round(stats["disk_bytes"] / (1024 * 1024), 3),
                    "ram_routing_kb": round(stats["ram_routing_bytes"] / 1024.0, 2),
                },
                "search_unfiltered": {
                    "recall_at_k_mean": round(statistics.mean(recalls), 4),
                    "qps": round(num_queries / max(total_q_sec, 1e-9), 1),
                    "p50_ms": round(percentile(lats_ms, 0.50), 3),
                    "p95_ms": round(percentile(lats_ms, 0.95), 3),
                    "p99_ms": round(percentile(lats_ms, 0.99), 3),
                    "wand_prune_rate_pct": round(100.0 * wand_pruned / max(total_ext_checks, 1), 2),
                    "cache_hit_rate_pct": round(100.0 * cache_hits / max(extents_read, 1), 2),
                },
                "search_filtered_10pct": {
                    "p50_ms": round(percentile(filt_lats_ms, 0.50), 3),
                    "p95_ms": round(percentile(filt_lats_ms, 0.95), 3),
                },
            }
            return report


def main() -> None:
    parser = argparse.ArgumentParser(description="BitDB v5.0 Reproducible Production Benchmark")
    parser.add_argument("--num-vectors", type=int, default=10_000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--quantization", choices=["float32", "int8"], default="float32")
    parser.add_argument("--metric", choices=["cosine", "dot", "l2"], default="cosine")
    parser.add_argument("--probes", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(
        num_vectors=args.num_vectors,
        dim=args.dim,
        num_queries=args.queries,
        top_k=args.top_k,
        quantization=args.quantization,
        metric=args.metric,
        probes=args.probes,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
