"""FastAPI Production HTTP/REST Server for BitDB."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from bitdb_sdk import BitDBError, PersistentClient

from .metrics import BitDBMetrics, ObservabilityMiddleware
from .schemas import (
    CompactRequest,
    CreateCollectionRequest,
    DeleteRequest,
    GetRequest,
    QueryRequest,
    SnapshotRequest,
    UpsertRequest,
)
from .security import (
    ApiKeyAuthenticator,
    Principal,
    TokenBucketRateLimiter,
    qualify_collection_name,
    unqualify_collection_name,
)


@dataclass
class ServerConfig:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("BITDB_DATA_DIR", "./bitdb_data")))
    api_keys: Dict[str, Principal] = field(default_factory=dict)
    rate_limit_rps: float = 0.0
    rate_limit_burst: int = 0
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    snapshot_root: Optional[Path] = None


def _parse_env_api_keys() -> Dict[str, Principal]:
    """Parses BITDB_API_KEYS env var format: 'key1:admin,key2:writer:tenantA,key3:reader:tenantA'."""
    raw = os.environ.get("BITDB_API_KEYS", "").strip()
    if not raw:
        return {}
    keys: Dict[str, Principal] = {}
    for entry in raw.split(","):
        parts = [p.strip() for p in entry.split(":") if p.strip()]
        if not parts:
            continue
        key = parts[0]
        role = parts[1] if len(parts) >= 2 else "admin"
        tenant = parts[2] if len(parts) >= 3 else None
        keys[key] = Principal(subject=f"key:{key[:6]}", role=role, tenant=tenant)
    return keys


def _translate_bitdb_error(exc: BitDBError) -> HTTPException:
    msg = str(exc)
    if "code=2" in msg or "not found" in msg.lower():
        return HTTPException(status_code=404, detail=msg)
    if "code=3" in msg or "already exists" in msg.lower():
        return HTTPException(status_code=409, detail=msg)
    if "code=1" in msg or "code=4" in msg or "mismatch" in msg.lower():
        return HTTPException(status_code=400, detail=msg)
    return HTTPException(status_code=500, detail=msg)


def create_app(config: Optional[ServerConfig] = None) -> FastAPI:
    cfg = config or ServerConfig(
        data_dir=Path(os.environ.get("BITDB_DATA_DIR", "./bitdb_data")),
        api_keys=_parse_env_api_keys(),
        rate_limit_rps=float(os.environ.get("BITDB_RATE_LIMIT_RPS", "0")),
        rate_limit_burst=int(os.environ.get("BITDB_RATE_LIMIT_BURST", "0")),
    )
    snap_root = (cfg.snapshot_root or (cfg.data_dir / "_snapshots")).resolve()

    metrics = BitDBMetrics()
    auth = ApiKeyAuthenticator(cfg.api_keys)
    limiter = TokenBucketRateLimiter(cfg.rate_limit_rps, cfg.rate_limit_burst)
    state: Dict[str, Any] = {"client": None, "ready": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        snap_root.mkdir(parents=True, exist_ok=True)
        client = PersistentClient(cfg.data_dir)
        state["client"] = client
        state["ready"] = True
        try:
            yield
        finally:
            state["ready"] = False
            client.close()
            state["client"] = None

    app = FastAPI(
        title="BitDB Vector Database Server",
        version="5.0.0",
        description="SSD-first columnar vector database with WAL durability, MVCC concurrency, metadata filtering, and hybrid BM25 search.",
        lifespan=lifespan,
    )

    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_client() -> PersistentClient:
        c = state.get("client")
        if c is None:
            raise HTTPException(status_code=503, detail="Database engine not initialized")
        return c

    def require_perm(perm: str):
        def _dep(request: Request) -> Principal:
            principal = auth.authenticate(request)
            limiter.check(principal.subject)
            if not principal.has_permission(perm):
                raise HTTPException(status_code=403, detail=f"Role '{principal.role}' lacks '{perm}' permission")
            return principal
        return _dep

    # ── Health & Observability Endpoints ──

    @app.get("/healthz")
    def healthz() -> Dict[str, Any]:
        return {"status": "ok", "version": "5.0.0"}

    @app.get("/readyz")
    def readyz() -> Dict[str, Any]:
        if not state.get("ready") or state.get("client") is None:
            raise HTTPException(status_code=503, detail="not ready")
        return {"status": "ready", "engine_version": state["client"].version}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(content=metrics.render_prometheus(), media_type="text/plain; version=0.0.4")

    # ── Collection Management ──

    @app.post("/v1/collections", status_code=201)
    def create_collection(
        req: CreateCollectionRequest,
        principal: Principal = Depends(require_perm("admin")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, req.name)
        try:
            col = client.create_collection(
                name=qname,
                dimension=req.dimension,
                metric=req.metric,
                quantization=req.quantization,
                sync_mode=req.sync_mode,
                initial_partitions=req.initial_partitions,
                split_threshold_extents=req.split_threshold_extents,
                extent_cache_mb=req.extent_cache_mb,
                wal_compact_threshold=req.wal_compact_threshold,
            )
            st = col.stats()
            st["name"] = req.name
            metrics.collection_vectors.labels(qname).set(0)
            return st
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.get("/v1/collections")
    def list_collections(principal: Principal = Depends(require_perm("read"))) -> Dict[str, Any]:
        client = get_client()
        raw_list = client.list_collections()
        visible = []
        for item in raw_list:
            unq = unqualify_collection_name(principal.tenant, item["name"])
            if unq is not None:
                item = dict(item)
                item["name"] = unq
                visible.append(item)
        return {"collections": visible}

    @app.get("/v1/collections/{name}")
    def get_collection_stats(name: str, principal: Principal = Depends(require_perm("read"))) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            st = client.get_collection(qname).stats()
            st["name"] = name
            return st
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.delete("/v1/collections/{name}")
    def delete_collection(name: str, principal: Principal = Depends(require_perm("admin"))) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            client.delete_collection(qname)
            return {"deleted": name}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    # ── Vector CRUD & Search ──

    @app.post("/v1/collections/{name}/upsert")
    def upsert_vectors(
        name: str,
        req: UpsertRequest,
        principal: Principal = Depends(require_perm("write")),
    ) -> Dict[str, Any]:
        if len(req.ids) != len(req.embeddings):
            raise HTTPException(status_code=400, detail="ids and embeddings length mismatch")
        if req.metadatas is not None and len(req.metadatas) != len(req.ids):
            raise HTTPException(status_code=400, detail="metadatas length mismatch")
        if req.documents is not None and len(req.documents) != len(req.ids):
            raise HTTPException(status_code=400, detail="documents length mismatch")

        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
            col.upsert(
                ids=req.ids,
                embeddings=req.embeddings,
                metadatas=req.metadatas,
                documents=req.documents,
            )
            metrics.upserted_vectors.labels(qname).inc(len(req.ids))
            metrics.collection_vectors.labels(qname).set(col.count())
            return {"upserted": len(req.ids)}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.post("/v1/collections/{name}/get")
    def get_vectors(
        name: str,
        req: GetRequest,
        principal: Principal = Depends(require_perm("read")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
            recs = col.get(req.ids, include_vectors=req.include_vectors)
            return {"records": recs}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.post("/v1/collections/{name}/delete")
    def delete_vectors(
        name: str,
        req: DeleteRequest,
        principal: Principal = Depends(require_perm("write")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
            col.delete(req.ids)
            metrics.collection_vectors.labels(qname).set(col.count())
            return {"deleted": len(req.ids)}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.post("/v1/collections/{name}/query")
    def query_vectors(
        name: str,
        req: QueryRequest,
        principal: Principal = Depends(require_perm("read")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        t0 = time.perf_counter()
        try:
            col = client.get_collection(qname)
            res = col.query(
                query_embedding=req.query_embedding,
                top_k=req.top_k,
                probes=req.probes,
                where=req.where,
                text_query=req.text_query,
                hybrid_alpha=req.hybrid_alpha,
                include_vectors=req.include_vectors,
            )
            metrics.query_latency.labels(qname).observe(time.perf_counter() - t0)
            return res
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    # ── Maintenance & Snapshots ──

    @app.post("/v1/collections/{name}/compact")
    def compact_collection(
        name: str,
        req: CompactRequest,
        principal: Principal = Depends(require_perm("admin")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
            col.compact(recalibrate_hyperplanes=req.recalibrate_hyperplanes)
            st = col.stats()
            st["name"] = name
            return st
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    def _safe_snapshot_path(raw: str) -> Path:
        candidate = (snap_root / raw).resolve()
        if not str(candidate).startswith(str(snap_root)):
            raise HTTPException(status_code=400, detail="Snapshot path escapes snapshot root")
        return candidate

    @app.post("/v1/collections/{name}/snapshots/export")
    def export_snapshot(
        name: str,
        req: SnapshotRequest,
        principal: Principal = Depends(require_perm("admin")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        dest = _safe_snapshot_path(req.path)
        try:
            client.get_collection(qname).export_snapshot(dest)
            return {"exported": req.path}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.post("/v1/collections/{name}/snapshots/import")
    def import_snapshot(
        name: str,
        req: SnapshotRequest,
        principal: Principal = Depends(require_perm("admin")),
    ) -> Dict[str, Any]:
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        src = _safe_snapshot_path(req.path)
        try:
            col = client.import_snapshot(qname, src)
            st = col.stats()
            st["name"] = name
            return st
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("BITDB_HOST", "0.0.0.0")
    port = int(os.environ.get("BITDB_PORT", "8000"))
    uvicorn.run("bitdb_server.app:create_app", factory=True, host=host, port=port)


if __name__ == "__main__":
    main()
