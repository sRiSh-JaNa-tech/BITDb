"""Workbench adapter for the official Microsoft diskannpy disk index."""

from pathlib import Path
from typing import Dict, Any, Optional

from .base import BasePrototypeAdapter, SearchResult, SearchItem, LatencyProfile, IndexStats
from benchmarks.industry.corpus import CorpusManager
from benchmarks.industry.engine_diskann import DiskANNEngine

class DiskANNAdapter(BasePrototypeAdapter):
    def __init__(self, key: str, info: Dict[str, Any]):
        super().__init__(key, info)
        self.corpus_manager = CorpusManager.get_instance()
        self.engine = DiskANNEngine(self.corpus_manager)
        self.engine.build_or_load()

    def get_stats(self) -> IndexStats:
        is_built = self.engine.is_built or self.engine._has_index()
        idx_size = self.engine.index_bytes()
        ram_bytes = self.engine.get_ram_bytes()

        return IndexStats(
            key=self.key,
            name=self.engine.name,
            description="Microsoft diskannpy StaticDiskIndex with graph/vector data on disk",
            is_built=is_built,
            has_binaries=True,
            total_index_bytes=idx_size,
            chunk_store_bytes=idx_size,
            doc_count=len(self.corpus_manager.doc_catalog),
            chunk_count=self.engine.N,
            extra_details={
                "backend": "diskannpy",
                "backend_version": "0.7.0",
                "metric": "mips_on_normalized_vectors",
                "index_topology": "Official DiskANN StaticDiskIndex",
                "data_placement": "Disk-backed graph and vector storage",
                "R_degree": self.engine.R,
                "L_search_beam": self.engine.L_search,
                "ram_footprint_mb": None,
                "ram_measurement": "not reported in shared-process shootout; use isolated process RSS",
                "disk_io_pattern": "DiskANN beam search I/O",
                "publication_baseline": "Microsoft-DiskANN",
            }
        )

    def search(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        beam_size = max(probes * 16, 64)
        items_raw, tel = self.engine.search(query, top_k=top_k, beam_size=beam_size)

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
            raw_stdout=f"[Microsoft DiskANN] StaticDiskIndex search; beam={beam_size or 2}.",
            exit_code=0
        )

    def rebuild_index(self) -> bool:
        self.engine.build_index()
        return True
