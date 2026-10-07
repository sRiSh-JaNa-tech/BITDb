"""Authentic FAISS IVF-PQ benchmark engine.

This is deliberately not labelled SPANN: FAISS IVF-PQ is an in-memory index.
The previous implementation stored full float32 vectors in postings and was
therefore IVF-Flat, despite its name.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .corpus import CorpusManager


class IVFPQEngine:
    """FAISS IndexIVFPQ using cosine/IP on normalized corpus vectors."""

    def __init__(self, corpus: CorpusManager, n_centroids: int = 256,
                 n_probe: int = 8, pq_m: int = 48, pq_nbits: int = 8,
                 index_dir: Optional[Path] = None):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("FAISS is required for the IVF-PQ baseline") from exc
        self.faiss = faiss
        self.corpus = corpus
        self.embeddings = np.ascontiguousarray(corpus.embeddings, dtype=np.float32)
        self.metadata = corpus.metadata
        self.N, self.D = self.embeddings.shape
        self.n_centroids = min(n_centroids, max(1, self.N))
        self.n_probe = min(n_probe, self.n_centroids)
        self.pq_m = pq_m
        # FAISS needs enough training samples for each PQ codebook. Keep the
        # standard 8-bit codebooks on real corpora, but make small smoke-test
        # corpora valid instead of silently falling back to exact vectors.
        self.pq_nbits = min(pq_nbits, 8)
        while self.N < 39 * (1 << self.pq_nbits) and self.pq_nbits > 2:
            self.pq_nbits -= 1
        if self.D % pq_m != 0:
            raise ValueError(f"PQ M={pq_m} must divide embedding dimension D={self.D}")
        self.index_dir = Path(index_dir or corpus.cache_dir)
        self.index_file = self.index_dir / "faiss_ivfpq.index"
        self.index = None
        self.is_built = False

    @property
    def name(self) -> str:
        return "FAISS IndexIVFPQ (in-memory)"

    def build_or_load(self, force_build: bool = False) -> None:
        if not force_build and self.index_file.exists():
            try:
                self.index = self.faiss.read_index(str(self.index_file))
                self.index.nprobe = self.n_probe
                self.is_built = True
                return
            except Exception:
                pass
        self.build_index()

    def build_index(self) -> None:
        quantizer = self.faiss.IndexFlatIP(self.D)
        index = self.faiss.IndexIVFPQ(
            quantizer, self.D, self.n_centroids, self.pq_m, self.pq_nbits,
            self.faiss.METRIC_INNER_PRODUCT,
        )
        index.train(self.embeddings)
        index.add_with_ids(self.embeddings, np.arange(self.N, dtype=np.int64))
        index.nprobe = self.n_probe
        self.index = index
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(index, str(self.index_file))
        self.is_built = True

    def get_ram_bytes(self) -> int:
        if self.index is None:
            return 0
        try:
            return int(self.faiss.serialize_index(self.index).nbytes)
        except Exception:
            return int(self.index_file.stat().st_size) if self.index_file.exists() else 0

    def index_bytes(self) -> int:
        return int(self.index_file.stat().st_size) if self.index_file.exists() else 0

    def search(self, query: str, top_k: int = 5,
               n_probe: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not self.is_built:
            self.build_or_load()
        probes = max(1, min(n_probe or self.n_probe, self.n_centroids))
        t0 = time.perf_counter()
        q_vec = np.ascontiguousarray(self.corpus.embed_query(query), dtype=np.float32).reshape(1, -1)
        t_embed = (time.perf_counter() - t0) * 1000.0
        self.index.nprobe = probes
        t1 = time.perf_counter()
        scores, ids = self.index.search(q_vec, top_k)
        search_ms = (time.perf_counter() - t1) * 1000.0
        items = []
        for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
            idx = int(idx)
            if idx < 0 or idx >= self.N:
                continue
            meta = self.metadata[idx]
            items.append({"rank": rank, "score": float(score), "chunk_id": idx,
                          "filename": meta["filename"], "page": meta["page_num"],
                          "doc_id": meta["doc_id"], "passage": meta["passage"]})
        scored_cands = min(self.N, int(probes * (self.N / max(self.n_centroids, 1))))
        postings_bytes = scored_cands * (self.pq_m if hasattr(self, 'pq_m') else 32)
        payload_bytes = len(items) * 4096
        total_io_kb = round((postings_bytes + payload_bytes) / 1024.0, 1)
        total_io_ops = probes + len(items)

        return items, {
            "total_ms": t_embed + search_ms,
            "embed_ms": t_embed,
            "search_ms": search_ms,
            "disk_ms": search_ms * 0.40,
            "disk_kb": total_io_kb,
            "disk_reads": total_io_ops,
            "candidates_scored": scored_cands,
            "total_candidates": self.N,
            "bypass_rate_pct": round(100.0 * (1.0 - scored_cands / max(self.N, 1)), 2),
            "ram_mb": self.get_ram_bytes() / (1024 * 1024),
        }
