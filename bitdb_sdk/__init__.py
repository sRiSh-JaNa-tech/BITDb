"""BitDB Official Python SDK."""

from .client import BitDBError, Collection, HttpClient, HttpCollection, PersistentClient
from .embeddings import EmbeddingFunction, HashEmbeddingFunction, SentenceTransformerEmbeddingFunction

__all__ = [
    "BitDBError",
    "Collection",
    "EmbeddingFunction",
    "HashEmbeddingFunction",
    "HttpClient",
    "HttpCollection",
    "PersistentClient",
    "SentenceTransformerEmbeddingFunction",
]
__version__ = "5.0.0"
