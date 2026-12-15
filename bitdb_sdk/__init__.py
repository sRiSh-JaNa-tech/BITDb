"""BitDB Official Python SDK."""

from .client import BitDBError, Collection, HttpClient, HttpCollection, PersistentClient
from .embeddings import (
    AutoEmbeddingFunction,
    EmbeddingFunction,
    HashEmbeddingFunction,
    OpenVINOEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)
from .ingest import (
    IngestResult,
    PDFChunk,
    PDFIngestor,
    collect_pdf_files,
    ensure_collection,
    extract_pdf_chunks,
    extract_pdf_chunks_from_bytes,
    ingest_pdfs,
    make_chunk_id,
)
from .migrate import MigrateResult, migrate_datastorage

__all__ = [
    "AutoEmbeddingFunction",
    "BitDBError",
    "Collection",
    "EmbeddingFunction",
    "HashEmbeddingFunction",
    "HttpClient",
    "HttpCollection",
    "IngestResult",
    "MigrateResult",
    "OpenVINOEmbeddingFunction",
    "PDFChunk",
    "PDFIngestor",
    "PersistentClient",
    "SentenceTransformerEmbeddingFunction",
    "collect_pdf_files",
    "ensure_collection",
    "extract_pdf_chunks",
    "extract_pdf_chunks_from_bytes",
    "ingest_pdfs",
    "make_chunk_id",
    "migrate_datastorage",
]
__version__ = "5.0.0"
