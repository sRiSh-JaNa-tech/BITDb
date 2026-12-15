"""BitDB Python SDK — PersistentClient (embedded libbitdb) & HttpClient (remote server)."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ._native import NativeBitDB
from .embeddings import EmbeddingFunction


class BitDBError(RuntimeError):
    """Base error raised by BitDB SDK operations."""


class Collection:
    """Handle to a single BitDB vector collection (embedded)."""

    def __init__(
        self,
        client: "PersistentClient",
        name: str,
        embedding_function: Optional[EmbeddingFunction] = None,
    ) -> None:
        self._client = client
        self.name = name
        self._ef = embedding_function

    def _check(self, code: int, action: str) -> None:
        if code != 0:
            raise BitDBError(f"{action} failed (code={code}): {self._client._native.last_error()}")

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
        metadatas: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        documents: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        if not ids:
            return
        if embeddings is None:
            if documents is None or self._ef is None:
                raise ValueError("Provide either `embeddings` or both `documents` and an `embedding_function`.")
            embeddings = self._ef([d or "" for d in documents])

        arr = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[0] != len(ids):
            raise ValueError(f"Expected embeddings shape ({len(ids)}, dim), got {arr.shape}")
        count, dim = int(arr.shape[0]), int(arr.shape[1])

        id_bytes = [s.encode("utf-8") for s in ids]
        id_arr = (ctypes.c_char_p * count)(*id_bytes)

        meta_arr = None
        if metadatas is not None:
            meta_bytes = [json.dumps(m).encode("utf-8") if m else b"" for m in metadatas]
            meta_arr = (ctypes.c_char_p * count)(*meta_bytes)

        doc_arr = None
        if documents is not None:
            doc_bytes = [d.encode("utf-8") if d is not None else b"" for d in documents]
            doc_arr = (ctypes.c_char_p * count)(*doc_bytes)

        vec_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        code = self._client._native.lib.bitdb_upsert_batch(
            self._client._handle,
            self.name.encode("utf-8"),
            ctypes.c_uint32(count),
            id_arr,
            vec_ptr,
            ctypes.c_uint32(dim),
            meta_arr,
            doc_arr,
        )
        self._check(code, "upsert")

    def add(
        self,
        ids: Sequence[str],
        embeddings: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
        metadatas: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        documents: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        self.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

    def get(self, ids: Sequence[str], include_vectors: bool = False) -> List[Dict[str, Any]]:
        if not ids:
            return []
        count = len(ids)
        id_bytes = [s.encode("utf-8") for s in ids]
        id_arr = (ctypes.c_char_p * count)(*id_bytes)
        ptr = self._client._native.lib.bitdb_get_json(
            self._client._handle,
            self.name.encode("utf-8"),
            ctypes.c_uint32(count),
            id_arr,
            ctypes.c_int(1 if include_vectors else 0),
        )
        raw = self._client._native.take_string(ptr)
        if raw is None:
            raise BitDBError(f"get failed: {self._client._native.last_error()}")
        return json.loads(raw)

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        count = len(ids)
        id_bytes = [s.encode("utf-8") for s in ids]
        id_arr = (ctypes.c_char_p * count)(*id_bytes)
        code = self._client._native.lib.bitdb_delete(
            self._client._handle,
            self.name.encode("utf-8"),
            ctypes.c_uint32(count),
            id_arr,
        )
        self._check(code, "delete")

    def query(
        self,
        query_embedding: Optional[Union[Sequence[float], np.ndarray]] = None,
        query_text: Optional[str] = None,
        top_k: int = 10,
        probes: int = 0,
        where: Optional[Dict[str, Any]] = None,
        text_query: Optional[str] = None,
        hybrid_alpha: float = 0.7,
        include_vectors: bool = False,
    ) -> Dict[str, Any]:
        if query_embedding is None:
            if query_text is None or self._ef is None:
                raise ValueError("Provide either `query_embedding` or both `query_text` and `embedding_function`.")
            query_embedding = self._ef([query_text])[0]

        arr = np.ascontiguousarray(np.asarray(query_embedding, dtype=np.float32))
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D query_embedding, got shape {arr.shape}")

        filter_bytes = json.dumps(where).encode("utf-8") if where else None
        lex_bytes = text_query.encode("utf-8") if text_query else None
        ptr = self._client._native.lib.bitdb_search_json(
            self._client._handle,
            self.name.encode("utf-8"),
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(int(arr.shape[0])),
            ctypes.c_uint32(int(top_k)),
            ctypes.c_uint32(int(probes)),
            filter_bytes,
            lex_bytes,
            ctypes.c_float(float(hybrid_alpha)),
            ctypes.c_int(1 if include_vectors else 0),
        )
        raw = self._client._native.take_string(ptr)
        if raw is None:
            raise BitDBError(f"query failed: {self._client._native.last_error()}")
        return json.loads(raw)

    def compact(self, recalibrate_hyperplanes: bool = False) -> None:
        code = self._client._native.lib.bitdb_compact(
            self._client._handle,
            self.name.encode("utf-8"),
            ctypes.c_int(1 if recalibrate_hyperplanes else 0),
        )
        self._check(code, "compact")

    def stats(self) -> Dict[str, Any]:
        ptr = self._client._native.lib.bitdb_collection_stats_json(
            self._client._handle,
            self.name.encode("utf-8"),
        )
        raw = self._client._native.take_string(ptr)
        if raw is None:
            raise BitDBError(f"stats failed: {self._client._native.last_error()}")
        return json.loads(raw)

    def count(self) -> int:
        return int(self.stats()["active_vectors"])

    def export_snapshot(self, dest_dir: Union[str, Path]) -> None:
        code = self._client._native.lib.bitdb_export_snapshot(
            self._client._handle,
            self.name.encode("utf-8"),
            str(dest_dir).encode("utf-8"),
        )
        self._check(code, "export_snapshot")


class PersistentClient:
    """Embedded persistent BitDB client backed directly by libbitdb (zero Python GIL lock on search)."""

    def __init__(self, path: Union[str, Path], lib_path: Optional[Path] = None) -> None:
        self.path = Path(path)
        self._native = NativeBitDB.get(lib_path)
        handle = self._native.lib.bitdb_open(str(self.path).encode("utf-8"))
        if not handle:
            raise BitDBError(f"Failed to open BitDB at {self.path}: {self._native.last_error()}")
        self._handle = handle

    @property
    def version(self) -> str:
        return self._native.version()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._native.lib.bitdb_close(self._handle)
            self._handle = None

    def __enter__(self) -> "PersistentClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def create_collection(
        self,
        name: str,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        quantization: str = "float32",
        sync_mode: str = "batch",
        initial_partitions: int = 16,
        split_threshold_extents: int = 4,
        extent_cache_mb: int = 32,
        wal_compact_threshold: int = 4096,
        embedding_function: Optional[EmbeddingFunction] = None,
    ) -> Collection:
        dim = dimension if dimension is not None else (embedding_function.dimension if embedding_function else 384)
        cfg = {
            "name": name,
            "dimension": int(dim),
            "metric": metric,
            "quantization": quantization,
            "sync_mode": sync_mode,
            "initial_partitions": int(initial_partitions),
            "split_threshold_extents": int(split_threshold_extents),
            "extent_cache_mb": int(extent_cache_mb),
            "wal_compact_threshold": int(wal_compact_threshold),
        }
        code = self._native.lib.bitdb_create_collection(self._handle, json.dumps(cfg).encode("utf-8"))
        if code != 0:
            raise BitDBError(f"create_collection('{name}') failed (code={code}): {self._native.last_error()}")
        return Collection(self, name, embedding_function=embedding_function)

    def get_collection(
        self,
        name: str,
        embedding_function: Optional[EmbeddingFunction] = None,
    ) -> Collection:
        col = Collection(self, name, embedding_function=embedding_function)
        col.stats()  # validate existence
        return col

    def get_or_create_collection(
        self,
        name: str,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        quantization: str = "float32",
        embedding_function: Optional[EmbeddingFunction] = None,
        **kwargs: Any,
    ) -> Collection:
        try:
            return self.get_collection(name, embedding_function=embedding_function)
        except BitDBError:
            return self.create_collection(
                name=name,
                dimension=dimension,
                metric=metric,
                quantization=quantization,
                embedding_function=embedding_function,
                **kwargs,
            )

    def delete_collection(self, name: str) -> None:
        code = self._native.lib.bitdb_delete_collection(self._handle, name.encode("utf-8"))
        if code != 0:
            raise BitDBError(f"delete_collection('{name}') failed (code={code}): {self._native.last_error()}")

    def list_collections(self) -> List[Dict[str, Any]]:
        ptr = self._native.lib.bitdb_list_collections_json(self._handle)
        raw = self._native.take_string(ptr)
        if raw is None:
            raise BitDBError(f"list_collections failed: {self._native.last_error()}")
        return json.loads(raw)

    def import_snapshot(self, collection_name: str, src_dir: Union[str, Path]) -> Collection:
        code = self._native.lib.bitdb_import_snapshot(
            self._handle,
            collection_name.encode("utf-8"),
            str(src_dir).encode("utf-8"),
        )
        if code != 0:
            raise BitDBError(f"import_snapshot failed (code={code}): {self._native.last_error()}")
        return Collection(self, collection_name)


class HttpCollection:
    """Remote collection handle talking to BitDB HTTP/REST server."""

    def __init__(self, client: "HttpClient", name: str) -> None:
        self._client = client
        self.name = name

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: Optional[Sequence[Sequence[float]]] = None,
        metadatas: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        documents: Optional[Sequence[Optional[str]]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ids": list(ids),
            "metadatas": list(metadatas) if metadatas is not None else None,
            "documents": list(documents) if documents is not None else None,
        }
        if embeddings is not None:
            payload["embeddings"] = [list(map(float, v)) for v in embeddings]
        return self._client._request("POST", f"/v1/collections/{self.name}/upsert", json=payload)

    def get(self, ids: Sequence[str], include_vectors: bool = False) -> List[Dict[str, Any]]:
        res = self._client._request(
            "POST",
            f"/v1/collections/{self.name}/get",
            json={"ids": list(ids), "include_vectors": include_vectors},
        )
        return res["records"]

    def delete(self, ids: Sequence[str]) -> Dict[str, Any]:
        return self._client._request("POST", f"/v1/collections/{self.name}/delete", json={"ids": list(ids)})

    def query(
        self,
        query_embedding: Optional[Sequence[float]] = None,
        query_text: Optional[str] = None,
        top_k: int = 10,
        probes: int = 0,
        where: Optional[Dict[str, Any]] = None,
        text_query: Optional[str] = None,
        hybrid: bool = False,
        hybrid_alpha: float = 0.7,
        include_vectors: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "top_k": top_k,
            "probes": probes,
            "where": where,
            "text_query": text_query,
            "hybrid": hybrid,
            "hybrid_alpha": hybrid_alpha,
            "include_vectors": include_vectors,
        }
        if query_embedding is not None:
            payload["query_embedding"] = list(map(float, query_embedding))
        if query_text is not None:
            payload["query_text"] = query_text
        return self._client._request("POST", f"/v1/collections/{self.name}/query", json=payload)

    def ingest_pdf(
        self,
        pdf_path: Union[str, Path],
        source: Optional[str] = None,
        batch_size: int = 64,
        compact: bool = True,
    ) -> Dict[str, Any]:
        import base64

        path = Path(pdf_path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        payload = {
            "filename": path.name,
            "pdf_base64": encoded,
            "source": source or path.name,
            "batch_size": batch_size,
            "compact": compact,
        }
        return self._client._request("POST", f"/v1/collections/{self.name}/ingest_pdf", json=payload)

    def compact(self, recalibrate_hyperplanes: bool = False) -> Dict[str, Any]:
        return self._client._request(
            "POST",
            f"/v1/collections/{self.name}/compact",
            json={"recalibrate_hyperplanes": recalibrate_hyperplanes},
        )

    def stats(self) -> Dict[str, Any]:
        return self._client._request("GET", f"/v1/collections/{self.name}")


class HttpClient:
    """HTTP client for remote BitDB Server (supports custom httpx client for testing)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        tenant: Optional[str] = None,
        timeout: float = 30.0,
        http_client: Any = None,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        headers: Dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if tenant:
            headers["X-BitDB-Tenant"] = tenant
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)
        self._extra_headers = headers if http_client is not None else {}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        if self._extra_headers:
            hdrs = dict(kwargs.pop("headers", {}))
            hdrs.update(self._extra_headers)
            kwargs["headers"] = hdrs
        resp = self._http.request(method, path, **kwargs)
        if resp.status_code >= 400:
            raise BitDBError(f"HTTP {resp.status_code} on {method} {path}: {resp.text}")
        return resp.json()

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def ready(self) -> Dict[str, Any]:
        return self._request("GET", "/readyz")

    def create_collection(
        self,
        name: str,
        dimension: Optional[int] = None,
        metric: str = "cosine",
        quantization: str = "float32",
        **kwargs: Any,
    ) -> HttpCollection:
        payload: Dict[str, Any] = {"name": name, "metric": metric, "quantization": quantization, **kwargs}
        if dimension is not None:
            payload["dimension"] = dimension
        self._request("POST", "/v1/collections", json=payload)
        return HttpCollection(self, name)

    def get_collection(self, name: str) -> HttpCollection:
        self._request("GET", f"/v1/collections/{name}")
        return HttpCollection(self, name)

    def delete_collection(self, name: str) -> None:
        self._request("DELETE", f"/v1/collections/{name}")

    def list_collections(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/v1/collections")["collections"]
