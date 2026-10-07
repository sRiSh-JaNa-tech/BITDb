"""
Workbench Adapter for In-Memory HNSW (Hierarchical Navigable Small World)
Industry Standard: Pinecone, Milvus, Qdrant, Weaviate, Meta FAISS.
"""

from pathlib import Path
from typing import Dict, Any, Optional

from .base import BasePrototypeAdapter, SearchResult, SearchItem, LatencyProfile, IndexStats
from benchmarks.industry.corpus import CorpusManager
from benchmarks.industry.engine_hnsw import HNSWEngine

class HNSWAdapter(BasePrototypeAdapter):
    def __init__(self, key: str, info: Dict[str, Any]):
        super().__init__(key, info)
        self.corpus_manager = CorpusManager.get_instance()
        self.engine = HNSWEngine(self.corpus_manager)
        self.engine.build_or_load()

    def get_stats(self) -> IndexStats:
        is_built = self.engine.is_built or self.engine.index_file.exists()
        idx_size = self.engine.index_file.stat().st_size if self.engine.index_file.exists() else 0
        ram_bytes = self.engine.get_ram_bytes()

        return IndexStats(
            key=self.key,
            name=self.info["name"],
            description=self.info["description"],
            is_built=is_built,
            has_binaries=True,
            total_index_bytes=idx_size,
            chunk_store_bytes=idx_size,
            doc_count=len(self.corpus_manager.doc_catalog),
            chunk_count=self.engine.N,
            extra_details={
                "index_topology": "Hierarchical Proximity Skip-Graph (HNSW)",
                "data_placement": "100% In-Memory DRAM",
                "M_neighbors": self.engine.M,
                "M0_base": self.engine.M0,
                "ef_search": self.engine.ef_search,
                "ram_footprint_mb": round(ram_bytes / (1024 * 1024), 2),
                "disk_io_pattern": "0 Disk I/O (Pure Memory Fetches)"
            }
        )

    def search(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        ef = max(probes * 16, 64)
        items_raw, tel = self.engine.search(query, top_k=top_k, ef=ef)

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
            raw_stdout="[HNSW Engine] In-memory graph traversal completed.",
            exit_code=0
        )

    def rebuild_index(self) -> bool:
        self.engine.build_index()
        return True
