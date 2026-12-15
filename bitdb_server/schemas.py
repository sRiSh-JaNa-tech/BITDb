"""Pydantic v2 request and response schemas for BitDB HTTP/REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class CreateCollectionRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    dimension: Optional[int] = Field(None, ge=1, le=65536)
    metric: Literal["cosine", "dot", "l2"] = "cosine"
    quantization: Literal["float32", "int8"] = "float32"
    sync_mode: Literal["always", "batch", "none"] = "batch"
    initial_partitions: int = Field(16, ge=1, le=4096)
    split_threshold_extents: int = Field(4, ge=1, le=256)
    extent_cache_mb: int = Field(32, ge=1, le=16384)
    wal_compact_threshold: int = Field(4096, ge=0, le=1_000_000)


class UpsertRequest(BaseModel):
    ids: List[str] = Field(..., min_length=1, max_length=10_000)
    embeddings: Optional[List[List[float]]] = Field(None, min_length=1, max_length=10_000)
    metadatas: Optional[List[Optional[Dict[str, Any]]]] = None
    documents: Optional[List[Optional[str]]] = None


class IngestPDFRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=256)
    pdf_base64: str = Field(..., min_length=1, max_length=70_000_000)
    source: Optional[str] = Field(None, max_length=512)
    batch_size: int = Field(64, ge=1, le=1024)
    compact: bool = True


class GetRequest(BaseModel):
    ids: List[str] = Field(..., min_length=1, max_length=10_000)
    include_vectors: bool = False


class DeleteRequest(BaseModel):
    ids: List[str] = Field(..., min_length=1, max_length=10_000)


class QueryRequest(BaseModel):
    query_embedding: Optional[List[float]] = Field(None, min_length=1, max_length=65536)
    query_text: Optional[str] = None
    top_k: int = Field(10, ge=1, le=1000)
    probes: int = Field(0, ge=0, le=65536)
    where: Optional[Dict[str, Any]] = None
    text_query: Optional[str] = None
    hybrid: bool = False
    hybrid_alpha: float = Field(0.7, ge=0.0, le=1.0)
    include_vectors: bool = False


class CompactRequest(BaseModel):
    recalibrate_hyperplanes: bool = False


class SnapshotRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=512)
