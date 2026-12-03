"""BitDB Official Python SDK."""

from .client import BitDBError, Collection, HttpClient, HttpCollection, PersistentClient
from .embeddings import (
    AutoEmbeddingFunction,
    EmbeddingFunction,
    HashEmbeddingFunction,
    OpenVINOEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)

__all__ = [
    "AutoEmbeddingFunction",
    "BitDBError",
    "Collection",
    "EmbeddingFunction",
    "HashEmbeddingFunction",
    "HttpClient",
    "HttpCollection",
    "OpenVINOEmbeddingFunction",
    "PersistentClient",
    "SentenceTransformerEmbeddingFunction",
]
__version__ = "5.0.0"
