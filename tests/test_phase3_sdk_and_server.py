"""Phase 3 Integration Tests: Python SDK (PersistentClient & HttpClient), HTTP Server, RBAC, Tenant Isolation, Rate Limiting & Prometheus Metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bitdb_sdk import BitDBError, HashEmbeddingFunction, HttpClient, PersistentClient
from bitdb_server import ServerConfig, create_app
from bitdb_server.security import Principal


def test_embedded_persistent_client_full_lifecycle(tmp_path: Path):
    ef = HashEmbeddingFunction(dimension=64)
    db_dir = tmp_path / "embedded_db"
    snap_dir = tmp_path / "snap_export"

    with PersistentClient(db_dir) as client:
        assert client.version == "5.0.0"
        col = client.create_collection("articles", embedding_function=ef, metric="cosine", wal_compact_threshold=0)

        col.upsert(
            ids=["a1", "a2", "a3"],
            documents=[
                "nvme flash columnar vector storage",
                "wal crash recovery mvcc transactions",
                "hnsw in memory graph index",
            ],
            metadatas=[
                {"category": "ssd", "year": 2025},
                {"category": "storage", "year": 2024},
                {"category": "graph", "year": 2023},
            ],
        )
        assert col.count() == 3

        col.compact(recalibrate_hyperplanes=False)
        res = col.query(query_text="nvme columnar storage", top_k=2, where={"year": {"$gte": 2024}})
        assert len(res["hits"]) == 2
        assert res["hits"][0]["id"] == "a1"

        # Hybrid search
        hres = col.query(query_text="mvcc", text_query="wal crash mvcc", top_k=2, hybrid_alpha=0.4)
        assert hres["hits"][0]["id"] == "a2"

        # Snapshot export & import
        col.export_snapshot(snap_dir)
        restored = client.import_snapshot("articles_copy", snap_dir)
        assert restored.count() == 3

        # Delete & get
        col.delete(["a3"])
        recs = col.get(["a1", "a3"], include_vectors=True)
        assert len(recs) == 1 and recs[0]["id"] == "a1" and len(recs[0]["vector"]) == 64

    # Reopen persistence check
    with PersistentClient(db_dir) as client2:
        names = {c["name"] for c in client2.list_collections()}
        assert {"articles", "articles_copy"}.issubset(names)
        assert client2.get_collection("articles").count() == 2


def test_http_server_crud_rbac_tenants_and_observability(tmp_path: Path):
    cfg = ServerConfig(
        data_dir=tmp_path / "server_data",
        api_keys={
            "admin-key": Principal(subject="admin", role="admin", tenant=None),
            "writer-a": Principal(subject="writer-a", role="writer", tenant="tenantA"),
            "reader-a": Principal(subject="reader-a", role="reader", tenant="tenantA"),
            "admin-a": Principal(subject="admin-a", role="admin", tenant="tenantA"),
            "admin-b": Principal(subject="admin-b", role="admin", tenant="tenantB"),
        },
    )
    app = create_app(cfg)

    with TestClient(app) as tc:
        # 1. Health & readiness
        assert tc.get("/healthz").status_code == 200
        assert tc.get("/readyz").json()["status"] == "ready"

        # 2. Unauthenticated request rejected (401)
        assert tc.get("/v1/collections").status_code == 401

        # 3. RBAC enforcement: writer cannot create collection (403), reader cannot upsert (403)
        r_forbid = tc.post(
            "/v1/collections",
            json={"name": "c1", "dimension": 4},
            headers={"Authorization": "Bearer writer-a"},
        )
        assert r_forbid.status_code == 403

        # 4. Cross-tenant header spoofing blocked (403)
        r_cross = tc.get(
            "/v1/collections",
            headers={"Authorization": "Bearer reader-a", "X-BitDB-Tenant": "tenantB"},
        )
        assert r_cross.status_code == 403

        # 5. Use HttpClient as Tenant A admin -> create collection, writer upserts, reader queries
        admin_a = HttpClient(http_client=tc, api_key="admin-a")
        admin_a.create_collection("kb", dimension=4, metric="cosine")

        writer_a = HttpClient(http_client=tc, api_key="writer-a")
        wcol = writer_a.get_collection("kb")
        wcol.upsert(
            ids=["v1", "v2"],
            embeddings=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            metadatas=[{"env": "prod"}, {"env": "dev"}],
            documents=["production nvme guide", "dev notes"],
        )

        reader_a = HttpClient(http_client=tc, api_key="reader-a")
        rcol = reader_a.get_collection("kb")
        with pytest.raises(BitDBError):
            rcol.upsert(ids=["v3"], embeddings=[[0.0, 0.0, 1.0, 0.0]])  # reader cannot write

        qres = rcol.query(query_embedding=[0.98, 0.02, 0.0, 0.0], top_k=2, where={"env": "prod"})
        assert len(qres["hits"]) == 1 and qres["hits"][0]["id"] == "v1"

        # 6. Tenant B cannot see Tenant A's collection
        admin_b = HttpClient(http_client=tc, api_key="admin-b")
        assert admin_b.list_collections() == []

        # 7. Compact & Prometheus metrics
        admin_a.get_collection("kb").compact()
        metrics_resp = tc.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "bitdb_http_requests_total" in metrics_resp.text
        assert "bitdb_upserted_vectors_total" in metrics_resp.text
        assert "bitdb_vector_query_duration_seconds" in metrics_resp.text


def test_http_server_rate_limiting(tmp_path: Path):
    cfg = ServerConfig(
        data_dir=tmp_path / "rl_data",
        rate_limit_rps=0.5,
        rate_limit_burst=2,
    )
    app = create_app(cfg)
    with TestClient(app) as tc:
        assert tc.get("/v1/collections").status_code == 200
        assert tc.get("/v1/collections").status_code == 200
        # 3rd immediate request exceeds burst=2 -> 429 Too Many Requests
        assert tc.get("/v1/collections").status_code == 429


def test_auto_embedding_hardware_priority(monkeypatch):
    """Verifies strict backend priority: CUDA > OpenVINO iGPU > CPU."""
    import bitdb_sdk.embeddings as emb_mod
    from bitdb_sdk import AutoEmbeddingFunction

    class _DummyST:
        def __init__(self, model_name, device="cpu", local_files_only=False):
            self.dimension = 384
            self.backend = device
            self.device_name = device

        def __call__(self, texts):
            return [[0.1] * 384 for _ in texts]

    class _DummyOV:
        def __init__(self, model_path=None, device="GPU", dimension=384):
            self.dimension = dimension
            self.backend = f"openvino_{device.lower()}"
            self.device_name = device

        def __call__(self, texts):
            return [[0.2] * 384 for _ in texts]

    monkeypatch.setattr(emb_mod, "SentenceTransformerEmbeddingFunction", _DummyST)
    monkeypatch.setattr(emb_mod, "OpenVINOEmbeddingFunction", _DummyOV)
    monkeypatch.delenv("BITDB_DEVICE", raising=False)

    fake_igpu = {"id": "GPU.0", "name": "Intel Iris Xe Graphics", "is_discrete": False, "is_integrated": True}

    # 1. Both CUDA and iGPU present -> CUDA wins over iGPU
    monkeypatch.setattr(emb_mod, "_detect_cuda_available", lambda: True)
    monkeypatch.setattr(emb_mod, "_detect_openvino_gpu", lambda: fake_igpu)
    fn_cuda = AutoEmbeddingFunction()
    assert fn_cuda.backend == "cuda"
    assert len(fn_cuda(["hello"])[0]) == 384

    # 2. No CUDA, iGPU present -> OpenVINO iGPU selected
    monkeypatch.setattr(emb_mod, "_detect_cuda_available", lambda: False)
    monkeypatch.setattr(emb_mod, "_detect_openvino_gpu", lambda: fake_igpu)
    fn_igpu = AutoEmbeddingFunction()
    assert fn_igpu.backend == "openvino_igpu"
    assert "Intel Iris Xe" in fn_igpu.device_name

    # 3. Neither CUDA nor iGPU present -> CPU fallback
    monkeypatch.setattr(emb_mod, "_detect_cuda_available", lambda: False)
    monkeypatch.setattr(emb_mod, "_detect_openvino_gpu", lambda: None)
    fn_cpu = AutoEmbeddingFunction()
    assert fn_cpu.backend == "cpu"

    # 4. Explicit override: device="igpu" when both present -> uses iGPU
    monkeypatch.setattr(emb_mod, "_detect_cuda_available", lambda: True)
    monkeypatch.setattr(emb_mod, "_detect_openvino_gpu", lambda: fake_igpu)
    fn_force_igpu = AutoEmbeddingFunction(device="igpu")
    assert fn_force_igpu.backend == "openvino_igpu"

