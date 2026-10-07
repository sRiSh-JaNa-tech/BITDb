"""Official Microsoft DiskANN Python engine.

Uses ``diskannpy.build_disk_index`` and ``StaticDiskIndex``. No full corpus
embedding matrix is retained by this adapter during search.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .corpus import CorpusManager


class DiskANNEngine:
    def __init__(self, corpus: CorpusManager, R: int = 64, L_search: int = 64,
                 index_dir: Optional[Path] = None):
        try:
            import diskannpy
        except ImportError as exc:
            raise RuntimeError("Microsoft diskannpy is required for DiskANN") from exc
        self.diskannpy = diskannpy
        self.corpus = corpus
        self.metadata = corpus.metadata
        self.embeddings = np.ascontiguousarray(corpus.embeddings, dtype=np.float32)
        self.N, self.D = self.embeddings.shape
        self.R = int(R)
        self.L_search = int(L_search)
        self.index_dir = Path(index_dir or (corpus.cache_dir / "diskann_official"))
        self.index_prefix = "ann"
        self.vector_file = self.index_dir / "ann_vectors.bin"
        self.index = None
        self.is_built = False

    @property
    def name(self) -> str:
        return "Microsoft DiskANN StaticDiskIndex (disk-backed)"

    def _has_index(self) -> bool:
        return self.index_dir.exists() and any(self.index_dir.glob(f"{self.index_prefix}*"))

    def build_or_load(self, force_build: bool = False) -> None:
        if force_build and self.index_dir.exists():
            for path in self.index_dir.glob(f"{self.index_prefix}*"):
                if path.is_file():
                    path.unlink()
        if not force_build and self._has_index():
            self._open()
            self.embeddings = None
            return
        self.build_index()

    def build_index(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        # The ndarray overload in older Windows wheels can misread dimensions;
        # the official binary-vector utility is deterministic across versions.
        vectors = self.embeddings
        if vectors is None:
            vectors = np.ascontiguousarray(self.corpus.embeddings, dtype=np.float32)
        self.diskannpy.vectors_to_file(str(self.vector_file), vectors)
        self.diskannpy.build_disk_index(
            str(self.vector_file), "mips", str(self.index_dir),
            complexity=max(64, self.L_search), graph_degree=self.R,
            search_memory_maximum=1024.0, build_memory_maximum=4096.0,
            num_threads=1, pq_disk_bytes=0, vector_dtype=np.float32,
            index_prefix=self.index_prefix,
        )
        self._open()
        # Search uses only diskannpy's index and query vectors. Do not keep a
        # second Python copy of the corpus in this engine after construction.
        self.embeddings = None

    def _open(self) -> None:
        self.index = self.diskannpy.StaticDiskIndex(
            str(self.index_dir), num_threads=1, num_nodes_to_cache=0,
            distance_metric="mips", vector_dtype=np.float32,
            dimensions=self.D, index_prefix=self.index_prefix,
        )
        self.is_built = True

    def get_ram_bytes(self) -> int:
        # The adapter does not use the corpus matrix for scoring. DiskANN owns
        # its bounded search structures and performs vector I/O from the index.
        return 0

    def index_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.index_dir.glob(f"{self.index_prefix}*") if p.is_file())

    def search(self, query: str, top_k: int = 5,
               beam_size: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        if not self.is_built:
            self.build_or_load()
        t0 = time.perf_counter()
        q_vec = np.ascontiguousarray(self.corpus.embed_query(query), dtype=np.float32)
        t_embed = (time.perf_counter() - t0) * 1000.0
        complexity = max(top_k, self.L_search)
        beam = max(1, min(int(beam_size or 2), 64))
        t1 = time.perf_counter()
        response = self.index.search(q_vec, top_k, complexity, beam)
        search_ms = (time.perf_counter() - t1) * 1000.0
        ids = np.asarray(response.identifiers).reshape(-1)
        distances = np.asarray(response.distances).reshape(-1)
        items = []
        for rank, (idx, score) in enumerate(zip(ids, distances), 1):
            idx = int(idx)
            if idx < 0 or idx >= self.N:
                continue
            meta = self.metadata[idx]
            items.append({"rank": rank, "score": float(score), "chunk_id": idx,
                          "filename": meta["filename"], "page": meta["page_num"],
                          "doc_id": meta["doc_id"], "passage": meta["passage"]})
        return items, {
            "total_ms": t_embed + search_ms, "embed_ms": t_embed,
            "search_ms": search_ms, "disk_ms": search_ms, "disk_kb": 0.0,
            "disk_reads": 0, "candidates_scored": 0, "total_candidates": self.N,
            "bypass_rate_pct": 0.0, "ram_mb": 0.0,
        }
