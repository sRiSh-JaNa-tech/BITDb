"""Prototype-4 (`BitDB/DataStorage`) to BitDB v5.0 migration utility."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Union

import numpy as np

from .client import HttpClient, PersistentClient
from .ingest import ensure_collection, make_chunk_id

_P4_DIMS = 384
_P4_EXTENT_BYTES = 131072
_P4_EXTENT_CAPACITY = 283
_P4_STAGE1_BYTES = 512 + (_P4_EXTENT_CAPACITY * 48)  # 14096
_P4_EMBEDDINGS_BYTES = _P4_EXTENT_CAPACITY * _P4_DIMS  # 108672
_P4_METADATA_BYTES = _P4_EXTENT_CAPACITY * 28  # 7924

_CATALOG_HDR_STRUCT = struct.Struct("<II")
_DOC_ENTRY_STRUCT = struct.Struct("<IIQIIQQ216s")
_EXTENT_HDR_STRUCT = struct.Struct("<IIII")
_CHUNK_META_STRUCT = struct.Struct("<QIIIII")


@dataclass(frozen=True)
class MigrateResult:
    """Summary telemetry returned after migrating Prototype-4 DataStorage."""

    collection: str
    documents_active: int
    chunks_migrated: int
    collection_vectors: int
    elapsed_seconds: float


def _load_active_catalog(cat_path: Path) -> Dict[int, str]:
    raw = cat_path.read_bytes()
    if len(raw) < _CATALOG_HDR_STRUCT.size:
        raise ValueError(f"Corrupt doc_catalog.bin at {cat_path}")
    num_docs, _ = _CATALOG_HDR_STRUCT.unpack_from(raw, 0)
    active: Dict[int, str] = {}
    offset = _CATALOG_HDR_STRUCT.size
    for _ in range(num_docs):
        if offset + _DOC_ENTRY_STRUCT.size > len(raw):
            break
        doc_id, _pages, _start, _cnt, is_deleted, _fsz, _mtime, fname_raw = _DOC_ENTRY_STRUCT.unpack_from(raw, offset)
        offset += _DOC_ENTRY_STRUCT.size
        if is_deleted == 0:
            fname = fname_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            active[doc_id] = fname or f"doc_{doc_id}"
    return active


def migrate_datastorage(
    client: Union[HttpClient, PersistentClient],
    datastorage_dir: Union[str, Path],
    collection_name: str = "cli",
    metric: str = "cosine",
    quantization: str = "int8",
    batch_size: int = 1000,
    compact: bool = True,
    on_batch: Optional[Callable[[int, int], None]] = None,
) -> MigrateResult:
    """Migrates active passages and int8 MiniLM vectors from Prototype-4 DataStorage into a v5.0 collection."""
    t0 = time.perf_counter()
    src = Path(datastorage_dir).expanduser()
    cat_path = src / "doc_catalog.bin"
    chunk_path = src / "chunk_store.bin"
    text_path = src / "pdf_text.bin"

    for p in (cat_path, chunk_path, text_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Prototype-4 storage file: {p}")

    active_docs = _load_active_catalog(cat_path)
    col = ensure_collection(
        client,
        name=collection_name,
        dimension=_P4_DIMS,
        metric=metric,
        quantization=quantization,
    )

    seen_offsets: Set[int] = set()
    pending_ids: List[str] = []
    pending_vecs: List[List[float]] = []
    pending_metas: List[Dict[str, Any]] = []
    pending_docs: List[str] = []
    migrated = 0

    def flush() -> None:
        nonlocal pending_ids, pending_vecs, pending_metas, pending_docs, migrated
        if not pending_ids:
            return
        col.upsert(
            ids=pending_ids,
            embeddings=pending_vecs,
            metadatas=pending_metas,
            documents=pending_docs,
        )
        migrated += len(pending_ids)
        if on_batch:
            on_batch(migrated, len(pending_ids))
        pending_ids, pending_vecs, pending_metas, pending_docs = [], [], [], []

    with chunk_path.open("rb") as chunk_f, text_path.open("rb") as text_f:
        text_f.seek(0, 2)
        text_file_size = text_f.tell()

        while True:
            block = chunk_f.read(_P4_EXTENT_BYTES)
            if not block or len(block) < _P4_STAGE1_BYTES + _P4_EMBEDDINGS_BYTES + _P4_METADATA_BYTES:
                break

            _, record_count, _, _ = _EXTENT_HDR_STRUCT.unpack_from(block, 0)
            if record_count == 0:
                continue
            record_count = min(record_count, _P4_EXTENT_CAPACITY)

            emb_buf = np.frombuffer(
                block,
                dtype=np.int8,
                count=record_count * _P4_DIMS,
                offset=_P4_STAGE1_BYTES,
            ).reshape(record_count, _P4_DIMS).astype(np.float32)

            norms = np.linalg.norm(emb_buf, axis=1, keepdims=True)
            emb_norm = emb_buf / np.maximum(norms, 1e-12)

            meta_start = _P4_STAGE1_BYTES + _P4_EMBEDDINGS_BYTES
            for slot in range(record_count):
                text_offset, text_length, doc_id, page_num, chunk_idx, _sig = _CHUNK_META_STRUCT.unpack_from(
                    block, meta_start + slot * _CHUNK_META_STRUCT.size
                )
                if doc_id not in active_docs:
                    continue
                if text_offset in seen_offsets:
                    continue
                if text_length == 0 or text_offset + text_length > text_file_size:
                    continue

                seen_offsets.add(text_offset)
                text_f.seek(text_offset)
                passage = text_f.read(text_length).decode("utf-8", errors="replace").strip()
                if not passage:
                    continue

                rel_name = active_docs[doc_id]
                pending_ids.append(make_chunk_id(f"{rel_name}:{text_offset}", page_num, chunk_idx))
                pending_vecs.append(emb_norm[slot].tolist())
                pending_metas.append(
                    {
                        "source": rel_name,
                        "filename": Path(rel_name).name,
                        "page": int(page_num),
                        "chunk": int(chunk_idx),
                        "doc_id": int(doc_id),
                    }
                )
                pending_docs.append(passage)

                if len(pending_ids) >= batch_size:
                    flush()

    flush()

    if compact and migrated > 0:
        col.compact(recalibrate_hyperplanes=True)

    stats = col.stats()
    return MigrateResult(
        collection=collection_name,
        documents_active=len(active_docs),
        chunks_migrated=migrated,
        collection_vectors=int(stats.get("active_vectors", 0)),
        elapsed_seconds=time.perf_counter() - t0,
    )
