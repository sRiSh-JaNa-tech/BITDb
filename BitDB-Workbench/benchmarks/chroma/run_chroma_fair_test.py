"""Standalone, local ChromaDB benchmark; intentionally not part of the shootout."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psutil

import sys

WORKBENCH_DIR = Path(__file__).resolve().parents[2]
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

from benchmarks.industry.corpus import CorpusManager
from benchmarks.runner import BENCHMARK_QUERIES


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def exact_ground_truth(corpus: CorpusManager, query_vector: np.ndarray, k: int) -> List[int]:
    scores = np.asarray(corpus.embeddings @ query_vector, dtype=np.float32)
    return np.argsort(-scores)[:k].astype(int).tolist()


def recall(retrieved: List[int], truth: List[int], k: int) -> float:
    truth_set = set(truth[:k])
    unique = []
    for item in retrieved:
        if item not in unique:
            unique.append(item)
    return len(set(unique[:k]) & truth_set) / float(k)


def build_collection(chromadb: Any, corpus: CorpusManager, index_dir: Path,
                     batch_size: int = 1_000) -> Any:
    client = chromadb.PersistentClient(path=str(index_dir))
    collection = client.get_or_create_collection(
        name="bitdb_fair_test",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    if collection.count() == 0:
        for start in range(0, len(corpus.metadata), batch_size):
            end = min(start + batch_size, len(corpus.metadata))
            ids, vectors, documents, metadatas = [], [], [], []
            for idx in range(start, end):
                meta = corpus.metadata[idx]
                ids.append(str(meta["text_offset"]))
                vectors.append(corpus.embeddings[idx].astype(np.float32).tolist())
                documents.append(meta.get("passage", ""))
                metadatas.append({
                    "text_offset": int(meta["text_offset"]),
                    "doc_id": int(meta.get("doc_id", 0)),
                    "filename": str(meta.get("filename", "")),
                    "page": int(meta.get("page_num", 0)),
                })
            collection.upsert(ids=ids, embeddings=vectors,
                              documents=documents, metadatas=metadatas)
    return client, collection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    import chromadb

    corpus = CorpusManager.get_instance()
    args.index_dir.mkdir(parents=True, exist_ok=True)
    baseline_rss = rss_mb()

    build_start = time.perf_counter()
    client, collection = build_collection(chromadb, corpus, args.index_dir)
    build_ms = (time.perf_counter() - build_start) * 1000.0
    after_build_rss = rss_mb()

    cold_start = time.perf_counter()
    cold_client = chromadb.PersistentClient(path=str(args.index_dir))
    cold_collection = cold_client.get_collection(
        name="bitdb_fair_test", embedding_function=None
    )
    cold_open_ms = (time.perf_counter() - cold_start) * 1000.0

    queries = BENCHMARK_QUERIES[:max(1, args.queries)]
    prepared = []
    for query in queries:
        vector = np.asarray(corpus.embed_query(query), dtype=np.float32)
        truth = exact_ground_truth(corpus, vector, args.top_k)
        prepared.append((query, vector, truth))

    for _, vector, _ in prepared[:args.warmup]:
        collection.query(query_embeddings=[vector.tolist()], n_results=args.top_k,
                         include=["metadatas", "distances"])

    samples: List[Dict[str, Any]] = []
    for query, vector, truth in prepared:
        start = time.perf_counter()
        result = collection.query(
            query_embeddings=[vector.tolist()],
            n_results=args.top_k,
            include=["metadatas", "distances"],
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        metas = (result.get("metadatas") or [[]])[0]
        retrieved = [int(meta["text_offset"]) for meta in metas if meta]
        samples.append({
            "query": query,
            "latency_ms": elapsed_ms,
            "recall_5": recall(retrieved, truth, 5),
            "recall_10": recall(retrieved, truth, min(10, args.top_k)),
            "retrieved_count": len(retrieved),
        })

    size_bytes = sum(p.stat().st_size for p in args.index_dir.rglob("*") if p.is_file())
    latencies = [sample["latency_ms"] for sample in samples]
    report = {
        "system": "ChromaDB PersistentClient",
        "mode": "local-persistent",
        "chroma_version": getattr(chromadb, "__version__", "unknown"),
        "metric": "cosine",
        "embedding_source": "BitDB CorpusManager precomputed vectors",
        "embedding_latency_included": False,
        "vectors": len(corpus.metadata),
        "dimension": int(corpus.embeddings.shape[1]),
        "queries": len(samples),
        "top_k": args.top_k,
        "collection_count": collection.count(),
        "build_ms": build_ms,
        "persistent_size_mb": size_bytes / (1024 * 1024),
        "rss_before_build_mb": baseline_rss,
        "rss_after_build_mb": after_build_rss,
        "rss_delta_after_build_mb": after_build_rss - baseline_rss,
        "cold_open_ms": cold_open_ms,
        "latency_mean_ms": statistics.mean(latencies) if latencies else 0.0,
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_p99_ms": percentile(latencies, 0.99),
        "recall_5_mean": statistics.mean(s["recall_5"] for s in samples) if samples else 0.0,
        "recall_10_mean": statistics.mean(s["recall_10"] for s in samples) if samples else 0.0,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "system", "vectors", "build_ms", "persistent_size_mb",
        "latency_p50_ms", "latency_p95_ms", "recall_10_mean",
    )}, indent=2))


if __name__ == "__main__":
    main()
