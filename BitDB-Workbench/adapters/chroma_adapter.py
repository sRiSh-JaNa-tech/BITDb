"""
Workbench Adapter for ChromaDB
"""

from pathlib import Path
from typing import Dict, Any, Optional

from .base import BasePrototypeAdapter, SearchResult, SearchItem, LatencyProfile, IndexStats
from benchmarks.industry.corpus import CorpusManager
from benchmarks.industry.engine_chroma import ChromaEngine

class ChromaAdapter(BasePrototypeAdapter):
    def __init__(self, key: str, info: Dict[str, Any]):
        super().__init__(key, info)
        self.corpus_manager = CorpusManager.get_instance()
        self.engine = ChromaEngine(self.corpus_manager)
        self.engine.build_index()

    def get_stats(self) -> IndexStats:
        is_built = self.engine.is_built
        idx_size = self.engine.get_index_size_mb() * 1024 * 1024 if is_built else 0
        ram_mb = self.engine.get_memory_usage_mb()

        return IndexStats(
            key=self.key,
            name=self.info["name"],
            description=self.info["description"],
            is_built=is_built,
            has_binaries=True,
            total_index_bytes=int(idx_size),
            chunk_store_bytes=int(idx_size),
            doc_count=len(self.corpus_manager.doc_catalog),
            chunk_count=len(self.corpus_manager.embeddings),
            extra_details={
                "index_topology": "HNSW (ChromaDB)",
                "data_placement": "SQLite + Local Parquet (Chroma)",
                "ram_footprint_mb": round(ram_mb, 2),
                "disk_io_pattern": "Persistent DB I/O"
            }
        )

    def search(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        items_raw, tel = self.engine.search(query, top_k=top_k)

        items = []
        for it in items_raw:
            items.append(SearchItem(
                rank=it.get("rank", 1),
                score=it["score"],
                filename=it.get("filename", ""),
                page=it.get("page", 1),
                passage=it.get("passage", ""),
                doc_id=it.get("doc_id"),
                chunk_idx=it.get("chunk_id"),
                text_offset=it.get("text_offset")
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
            raw_stdout="[ChromaDB] Persistent SQLite/HNSW query completed.",
            exit_code=0
        )

    def rebuild_index(self) -> bool:
        self.engine.build_index(force_build=True)
        return True

    def is_daemon_running(self) -> bool:
        return True

    def start_daemon(self, probes: int = 4):
        pass

    def stop_daemon(self):
        pass
