"""Workbench adapter for FAISS IndexIVFPQ (an in-memory IVF-PQ baseline)."""

from pathlib import Path
from typing import Dict, Any, Optional

from .base import BasePrototypeAdapter, SearchResult, SearchItem, LatencyProfile, IndexStats
from benchmarks.industry.corpus import CorpusManager
from benchmarks.industry.engine_ivfpq import IVFPQEngine

class IVFPQAdapter(BasePrototypeAdapter):
    def __init__(self, key: str, info: Dict[str, Any]):
        super().__init__(key, info)
        self.corpus_manager = CorpusManager.get_instance()
        self.engine = IVFPQEngine(self.corpus_manager)
        self.engine.build_or_load()

    def get_stats(self) -> IndexStats:
        is_built = self.engine.is_built or self.engine.index_file.exists()
        idx_size = self.engine.index_bytes()
        ram_bytes = self.engine.get_ram_bytes()

        return IndexStats(
            key=self.key,
            name=self.engine.name,
            description="FAISS IndexIVFPQ; compressed vectors and codebooks resident in RAM",
            is_built=is_built,
            has_binaries=True,
            total_index_bytes=idx_size,
            chunk_store_bytes=idx_size,
            doc_count=len(self.corpus_manager.doc_catalog),
            chunk_count=self.engine.N,
            extra_details={
                "backend": "faiss",
                "backend_version": getattr(self.engine.faiss, "__version__", "unknown"),
                "metric": "inner_product_on_normalized_vectors",
                "index_topology": "IndexIVFPQ (Voronoi + product quantization)",
                "data_placement": "In-memory FAISS index (not SSD-resident)",
                "centroids_count": self.engine.n_centroids,
                "n_probe": self.engine.n_probe,
                "ram_footprint_mb": round(ram_bytes / (1024 * 1024), 2),
                "disk_io_pattern": "none during search; index is memory resident",
                "publication_baseline": "FAISS-IVF-PQ",
            }
        )

    def search(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        n_probe = max(probes, 4)
        items_raw, tel = self.engine.search(query, top_k=top_k, n_probe=n_probe)

        items = []
        for it in items_raw:
            items.append(SearchItem(
                rank=it["rank"],
                score=it["score"],
                filename=it["filename"],
                page=it["page"],
                passage=it["passage"],
                doc_id=it.get("doc_id"),
                chunk_idx=it.get("chunk_id")
            ))

        latency = LatencyProfile(
            embed_ms=tel.get("embed_ms", 0.0),
            disk_ms=tel.get("disk_ms", 0.0),
            scored_candidates=tel.get("candidates_scored", 0),
            total_candidates=tel.get("total_candidates", 0),
            bypass_rate_pct=tel.get("bypass_rate_pct", 0.0),
            bulk_read_kb=tel.get("disk_kb", 0.0),
            segments_probed=tel.get("disk_reads", 0),
            passage_ms=0.0,
            total_ms=tel.get("total_ms", 0.0)
        )

        return SearchResult(
            query=query,
            top_k=top_k,
            probes=probes,
            items=items,
            latency=latency,
            raw_stdout=f"[FAISS IVF-PQ] nprobe={n_probe}; in-memory search (no SSD postings read).",
            exit_code=0
        )

    def rebuild_index(self) -> bool:
        self.engine.build_index()
        return True
