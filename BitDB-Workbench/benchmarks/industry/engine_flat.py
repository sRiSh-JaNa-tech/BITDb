"""
Flat Exact Scan (BLAS Ground Truth) Engine
Computes exact inner products across all vectors to establish 100% ground truth Recall@K.
"""

import time
from typing import List, Dict, Any, Tuple
import numpy as np

from .corpus import CorpusManager

class FlatEngine:
    def __init__(self, corpus: CorpusManager):
        self.corpus = corpus
        self.embeddings = corpus.embeddings  # (N, 384) float32 normalized
        self.metadata = corpus.metadata
        self.N, self.D = self.embeddings.shape

    @property
    def name(self) -> str:
        return "Exact Flat (BLAS Ground Truth)"

    def get_ram_bytes(self) -> int:
        return self.embeddings.nbytes

    def search(self, query: str, top_k: int = 5, use_int8: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Executes exact brute-force scan via BLAS dot products."""
        t0 = time.perf_counter()
        q_vec = self.corpus.embed_query(query)
        t_embed = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if use_int8:
            q_vec_i8 = np.clip(np.round(q_vec * 127.0), -128, 127).astype(np.int8)
            sims = np.dot(self.corpus.raw_int8.astype(np.int32), q_vec_i8.astype(np.int32))
        else:
            sims = np.dot(self.embeddings, q_vec)
        
        top_indices = np.argpartition(sims, -top_k)[-top_k:]
        # Sort top-k descending
        top_indices = top_indices[np.argsort(-sims[top_indices])]
        t_search = (time.perf_counter() - t1) * 1000.0

        items = []
        for rank, idx in enumerate(top_indices, 1):
            meta = self.metadata[idx]
            items.append({
                "rank": rank,
                "score": float(sims[idx]),
                "chunk_id": int(idx),
                "filename": meta["filename"],
                "page": meta["page_num"],
                "doc_id": meta["doc_id"],
                "passage": meta["passage"]
            })

        telemetry = {
            "total_ms": t_embed + t_search,
            "embed_ms": t_embed,
            "search_ms": t_search,
            "disk_ms": 0.0,
            "disk_kb": 0.0,
            "disk_reads": 0,
            "candidates_scored": self.N,
            "total_candidates": self.N,
            "ram_mb": self.get_ram_bytes() / (1024 * 1024)
        }

        return items, telemetry
