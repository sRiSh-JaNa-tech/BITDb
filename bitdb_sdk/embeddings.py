"""Pluggable embedding function interfaces for BitDB SDK (decoupled from C++ core)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Protocol, Sequence


class EmbeddingFunction(Protocol):
    """Protocol compatible with ChromaDB-style embedding functions."""

    dimension: int

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        ...


class HashEmbeddingFunction:
    """Deterministic lightweight bag-of-words hashed embedding function (zero ML deps)."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self.dimension
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 1e-12:
                vec = [x / norm for x in vec]
            out.append(vec)
        return out


class SentenceTransformerEmbeddingFunction:
    """Optional HuggingFace SentenceTransformer embedding adapter."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        arr = self._model.encode(list(texts), normalize_embeddings=True)
        return [row.astype(float).tolist() for row in arr]
