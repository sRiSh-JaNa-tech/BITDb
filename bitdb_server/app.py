"""FastAPI Production HTTP/REST Server for BitDB."""

from __future__ import annotations

import base64
import importlib.util
import os
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from bitdb_sdk import (
    AutoEmbeddingFunction,
    BitDBError,
    PersistentClient,
    extract_pdf_chunks_from_bytes,
    make_chunk_id,
)

from .metrics import BitDBMetrics, ObservabilityMiddleware
from .schemas import (
    CompactRequest,
    CreateCollectionRequest,
    DeleteRequest,
    GetRequest,
    IngestPDFRequest,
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
    embedder: Optional[Any] = None
    enable_embedder: Optional[bool] = None
    embedder_device: Optional[str] = None
    require_embedder: bool = False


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


def _init_and_warm_embedder(cfg: ServerConfig) -> Optional[Any]:
    """Initializes hardware-accelerated embedder and runs a warmup pass before serving."""
    if cfg.embedder is not None:
        return cfg.embedder

    env_disabled = os.environ.get("BITDB_DISABLE_EMBEDDER", "0") == "1"
    enabled = (not env_disabled) if cfg.enable_embedder is None else cfg.enable_embedder
    if not enabled:
        print("[BitDB Server] Server-side embedder disabled (vector-only mode).", flush=True)
        return None

    t0 = time.perf_counter()
    print("[BitDB Server] Initializing accelerator & loading embedding model...", flush=True)
    try:
        device = cfg.embedder_device or os.environ.get("BITDB_DEVICE") or None
        embedder = AutoEmbeddingFunction(device=device)
        embedder(["bitdb server warmup"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[BitDB Server] Embedder ready & warmed up in {elapsed_ms:.0f} ms: "
            f"{getattr(embedder, 'backend', 'unknown')} ({getattr(embedder, 'device_name', 'unknown')}, dim={embedder.dimension})",
            flush=True,
        )
        return embedder
    except Exception as exc:
        if cfg.require_embedder:
            raise RuntimeError(f"Failed to initialize server embedder: {exc}") from exc
        print(f"[BitDB Server] Warning: Server embedder unavailable ({exc}); running in vector-only mode.", flush=True)
        return None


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
    embed_lock = threading.Lock()
    state: Dict[str, Any] = {"client": None, "embedder": None, "ready": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        snap_root.mkdir(parents=True, exist_ok=True)
        print(f"[BitDB Server] Opening storage engine at '{cfg.data_dir}'...", flush=True)
        client = PersistentClient(cfg.data_dir)
        cols = client.list_collections()
        print(f"[BitDB Server] Storage engine ready (v{client.version}, {len(cols)} collection(s) loaded).", flush=True)
        embedder = _init_and_warm_embedder(cfg)
        state["client"] = client
        state["embedder"] = embedder
        state["ready"] = True
        try:
            yield
        finally:
            state["ready"] = False
            state["embedder"] = None
            client.close()
            state["client"] = None

    app = FastAPI(
        title="BitDB Vector Database Server",
        version="5.0.0",
        description="SSD-first columnar vector database with WAL durability, MVCC concurrency, metadata filtering, server-side embeddings, and hybrid BM25 search.",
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

    def get_embedder() -> Any:
        emb = state.get("embedder")
        if emb is None:
            raise HTTPException(
                status_code=503,
                detail="Server-side embedder is not active; provide numeric embeddings or start server with embedder enabled.",
            )
        return emb

    def embed_texts(embedder: Any, texts: Sequence[str], batch_size: int = 64) -> List[List[float]]:
        """Serializes accelerator inference across worker threads and caps batch VRAM usage."""
        out: List[List[float]] = []
        with embed_lock:
            for start in range(0, len(texts), batch_size):
                out.extend(embedder(texts[start : start + batch_size]))
        return out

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
        emb = state.get("embedder")
        emb_info = (
            {
                "enabled": True,
                "backend": getattr(emb, "backend", "unknown"),
                "device": getattr(emb, "device_name", "unknown"),
                "dimension": int(emb.dimension),
            }
            if emb is not None
            else {"enabled": False}
        )
        return {
            "status": "ready",
            "engine_version": state["client"].version,
            "embedder": emb_info,
        }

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
        emb = state.get("embedder")
        dim = req.dimension if req.dimension is not None else (int(emb.dimension) if emb is not None else 384)
        qname = qualify_collection_name(principal.tenant, req.name)
        try:
            col = client.create_collection(
                name=qname,
                dimension=dim,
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

    # ── Vector CRUD, Server-Side Text/PDF Ingestion & Search ──

    @app.post("/v1/collections/{name}/upsert")
    def upsert_vectors(
        name: str,
        req: UpsertRequest,
        principal: Principal = Depends(require_perm("write")),
    ) -> Dict[str, Any]:
        if req.metadatas is not None and len(req.metadatas) != len(req.ids):
            raise HTTPException(status_code=400, detail="metadatas length mismatch")
        if req.documents is not None and len(req.documents) != len(req.ids):
            raise HTTPException(status_code=400, detail="documents length mismatch")

        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

        embeddings = req.embeddings
        if embeddings is None:
            if req.documents is None:
                raise HTTPException(status_code=400, detail="Provide either embeddings or documents")
            embedder = get_embedder()
            embeddings = embed_texts(embedder, [d or "" for d in req.documents])
        elif len(req.ids) != len(embeddings):
            raise HTTPException(status_code=400, detail="ids and embeddings length mismatch")

        try:
            col.upsert(
                ids=req.ids,
                embeddings=embeddings,
                metadatas=req.metadatas,
                documents=req.documents,
            )
            metrics.upserted_vectors.labels(qname).inc(len(req.ids))
            metrics.collection_vectors.labels(qname).set(col.count())
            return {"upserted": len(req.ids)}
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

    @app.post("/v1/collections/{name}/ingest_pdf")
    def ingest_pdf(
        name: str,
        req: IngestPDFRequest,
        principal: Principal = Depends(require_perm("write")),
    ) -> Dict[str, Any]:
        embedder = get_embedder()
        client = get_client()
        qname = qualify_collection_name(principal.tenant, name)
        try:
            col = client.get_collection(qname)
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

        try:
            pdf_bytes = base64.b64decode(req.pdf_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 PDF payload: {exc}") from exc

        if len(pdf_bytes) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="PDF exceeds 50 MB server upload limit")

        try:
            chunks = extract_pdf_chunks_from_bytes(pdf_bytes)
        except ImportError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF '{req.filename}': {exc}") from exc

        if not chunks:
            return {"filename": req.filename, "chunks_upserted": 0, "collection_vectors": col.count()}

        source_label = req.source or req.filename
        total_upserted = 0
        try:
            for start in range(0, len(chunks), req.batch_size):
                batch = chunks[start : start + req.batch_size]
                docs = [c.text for c in batch]
                ids = [make_chunk_id(source_label, c.page, c.chunk_index) for c in batch]
                metas = [
                    {
                        "source": source_label,
                        "filename": req.filename,
                        "page": c.page,
                        "chunk": c.chunk_index,
                    }
                    for c in batch
                ]
                embs = embed_texts(embedder, docs, batch_size=min(64, req.batch_size))
                col.upsert(ids=ids, embeddings=embs, metadatas=metas, documents=docs)
                total_upserted += len(batch)

            metrics.upserted_vectors.labels(qname).inc(total_upserted)
            if req.compact and total_upserted > 0:
                col.compact(recalibrate_hyperplanes=True)
            total_vectors = col.count()
            metrics.collection_vectors.labels(qname).set(total_vectors)
            return {
                "filename": req.filename,
                "chunks_upserted": total_upserted,
                "collection_vectors": total_vectors,
            }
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
        try:
            col = client.get_collection(qname)
        except BitDBError as exc:
            raise _translate_bitdb_error(exc)

        embed_ms = 0.0
        query_embedding = req.query_embedding
        if query_embedding is None:
            if not req.query_text or not req.query_text.strip():
                raise HTTPException(status_code=400, detail="Provide either query_embedding or query_text")
            embedder = get_embedder()
            t_emb0 = time.perf_counter()
            query_embedding = embed_texts(embedder, [req.query_text])[0]
            embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        lexical_query = req.text_query if req.text_query is not None else (req.query_text if req.hybrid else None)

        t0 = time.perf_counter()
        try:
            res = col.query(
                query_embedding=query_embedding,
                top_k=req.top_k,
                probes=req.probes,
                where=req.where,
                text_query=lexical_query,
                hybrid_alpha=req.hybrid_alpha,
                include_vectors=req.include_vectors,
            )
            metrics.query_latency.labels(qname).observe(time.perf_counter() - t0)
            res.setdefault("stats", {})["embed_ms"] = round(embed_ms, 3)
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


def build_server_parser() -> "argparse.ArgumentParser":
    import argparse

    parser = argparse.ArgumentParser(description="BitDB HTTP/REST Vector Database Server.")
    parser.add_argument("--host", default=os.environ.get("BITDB_HOST", "0.0.0.0"), help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("BITDB_PORT", "8000")), help="Bind port (default: 8000)")
    parser.add_argument("--data-dir", default=os.environ.get("BITDB_DATA_DIR", "./bitdb_data"), help="Persistent data directory")
    parser.add_argument("--device", default=os.environ.get("BITDB_DEVICE"), help="Accelerator override: cuda, igpu, cpu")
    parser.add_argument("--no-embedder", action="store_true", help="Run server in vector-only mode without loading an embedding model")
    parser.add_argument("--require-embedder", action="store_true", help="Fail startup if embedding model cannot be loaded")
    parser.add_argument("--rate-limit-rps", type=float, default=float(os.environ.get("BITDB_RATE_LIMIT_RPS", "0")), help="Requests/sec per key (0 = disabled)")
    parser.add_argument("--rate-limit-burst", type=int, default=int(os.environ.get("BITDB_RATE_LIMIT_BURST", "0")), help="Token-bucket burst size")
    parser.add_argument("--log-level", default=os.environ.get("BITDB_LOG_LEVEL", "info"), choices=["critical", "error", "warning", "info", "debug"])
    return parser


def _maybe_reexec_server_venv(no_embedder: bool, argv: Optional[list[str]]) -> None:
    if no_embedder or argv is not None or os.environ.get("BITDB_SERVER_REEXEC") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if os.environ.get("BITDB_DISABLE_EMBEDDER", "0") == "1":
        return
    has_emb = (
        importlib.util.find_spec("openvino") is not None
        or importlib.util.find_spec("sentence_transformers") is not None
    )
    if has_emb:
        return
    repo_root = Path(__file__).resolve().parent.parent
    venv_py = repo_root / "BitDB" / "bitdb" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        venv_py = repo_root / "BitDB" / "bitdb" / "bin" / "python"
    if venv_py.is_file() and venv_py.resolve() != Path(sys.executable).resolve():
        env = dict(os.environ)
        env["BITDB_SERVER_REEXEC"] = "1"
        rc = subprocess.call([str(venv_py), "-m", "bitdb_server", *sys.argv[1:]], env=env)
        raise SystemExit(rc)


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    args = build_server_parser().parse_args(argv)
    _maybe_reexec_server_venv(args.no_embedder, argv)

    cfg = ServerConfig(
        data_dir=Path(args.data_dir),
        api_keys=_parse_env_api_keys(),
        rate_limit_rps=args.rate_limit_rps,
        rate_limit_burst=args.rate_limit_burst,
        enable_embedder=not args.no_embedder,
        embedder_device=args.device,
        require_embedder=args.require_embedder or (os.environ.get("BITDB_REQUIRE_EMBEDDER", "0") == "1"),
    )
    app = create_app(cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
