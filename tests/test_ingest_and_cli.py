"""Tests for PDF ingestion pipeline (`bitdb_sdk.ingest`), server-side embeddings, and thin `bitdb` CLI."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
from fastapi.testclient import TestClient

import bitdb_sdk.ingest as ingest_mod
from bitdb_sdk import (
    HashEmbeddingFunction,
    HttpClient,
    PDFChunk,
    PDFIngestor,
    PersistentClient,
    collect_pdf_files,
    extract_pdf_chunks,
)
from bitdb_sdk.cli import _parse_repl_query_flags, build_parser, main as cli_main
from bitdb_server import ServerConfig, create_app
from bitdb_server.app import build_server_parser


def _write_minimal_pdf(path: Path, pages: List[str]) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_collect_pdf_files_single_and_recursive_dir(tmp_path: Path):
    sub = tmp_path / "nested"
    hidden = tmp_path / ".quarantine"
    sub.mkdir()
    hidden.mkdir()

    p1 = tmp_path / "alpha.pdf"
    p2 = sub / "beta.PDF"
    ignored_txt = tmp_path / "notes.txt"
    ignored_hidden = hidden / "bad.pdf"

    for f in (p1, p2, ignored_txt, ignored_hidden):
        f.write_bytes(b"%PDF-1.4\n")

    assert collect_pdf_files(p1) == [p1]
    assert collect_pdf_files(tmp_path) == [p1, p2]

    with pytest.raises(ValueError, match="Expected a .pdf file"):
        collect_pdf_files(ignored_txt)

    with pytest.raises(FileNotFoundError):
        collect_pdf_files(tmp_path / "missing.pdf")


def test_extract_pdf_chunks_and_idempotent_embedded_ingest(tmp_path: Path):
    pdf_a = tmp_path / "nvme.pdf"
    pdf_b = tmp_path / "sub" / "wal.pdf"
    pdf_b.parent.mkdir()

    _write_minimal_pdf(
        pdf_a,
        [
            "NVMe Columnar Extents. BitDB aligns vector extents to 128 KB flash pages for sequential SSD scans. "
            "Cauchy-Schwarz upper bounds prune irrelevant extents with zero disk reads."
        ],
    )
    _write_minimal_pdf(
        pdf_b,
        [
            "Durable Write-Ahead Log. Every mutation is CRC32C checksummed and replayed on crash recovery. "
            "MVCC snapshots provide lock-free concurrent vector queries."
        ],
    )

    chunks = extract_pdf_chunks(pdf_a)
    assert len(chunks) >= 1
    assert "NVMe" in chunks[0].text

    ef = HashEmbeddingFunction(dimension=64)
    with PersistentClient(tmp_path / "db") as client:
        ingestor = PDFIngestor(client=client, embedding_function=ef, batch_size=2)
        res1 = ingestor.ingest(tmp_path, collection_name="docs")
        assert res1.files_found == 2
        assert res1.files_ingested == 2
        assert res1.chunks_upserted >= 2

        res2 = ingestor.ingest(tmp_path, collection_name="docs")
        assert res2.collection_vectors == res1.collection_vectors


def test_server_side_text_upsert_query_and_pdf_upload(tmp_path: Path):
    pdf_path = tmp_path / "genai.pdf"
    _write_minimal_pdf(
        pdf_path,
        ["Generative AI models produce original text, images, sound, and computer code on demand."],
    )

    ef = HashEmbeddingFunction(dimension=64)
    app = create_app(ServerConfig(data_dir=tmp_path / "srv_data", embedder=ef))

    with TestClient(app) as tc:
        http_client = HttpClient(http_client=tc)
        ready = http_client.ready()
        assert ready["status"] == "ready"
        assert ready["embedder"]["enabled"] is True
        assert ready["embedder"]["dimension"] == 64

        # Create collection omitting dimension -> defaults to server embedder dimension
        col = http_client.create_collection("kb", metric="cosine", quantization="int8")

        # Upsert text documents with ZERO embeddings sent by client
        col.upsert(
            ids=["d1", "d2"],
            documents=["nvme flash columnar vector storage", "wal crash recovery mvcc"],
            metadatas=[{"topic": "ssd"}, {"topic": "wal"}],
        )

        # Query with plain query_text only (server embeds it)
        res = col.query(query_text="nvme columnar storage", top_k=1)
        assert len(res["hits"]) == 1
        assert res["hits"][0]["id"] == "d1"
        assert "embed_ms" in res["stats"]

        # Upload a raw PDF directly to the server's /ingest_pdf endpoint
        pdf_res = col.ingest_pdf(pdf_path)
        assert pdf_res["chunks_upserted"] >= 1
        q_pdf = col.query(query_text="generative ai original text code", top_k=1, hybrid=True)
        assert len(q_pdf["hits"]) == 1
        assert q_pdf["hits"][0]["metadata"]["filename"] == "genai.pdf"


def test_thin_cli_ingest_query_and_repl_using_server_embeddings(tmp_path: Path, monkeypatch, capsys):
    pdf_dir = tmp_path / "pdfs"
    sub = pdf_dir / "ai"
    sub.mkdir(parents=True)
    f1 = pdf_dir / "ssd.pdf"
    f2 = sub / "genai.pdf"
    f1.write_bytes(b"%PDF-1.4\n")
    f2.write_bytes(b"%PDF-1.4\n")

    fake_chunks = {
        f1.resolve(): [
            PDFChunk(page=0, chunk_index=0, text="NVMe solid state drives use 128 KB aligned columnar vector extents."),
        ],
        f2.resolve(): [
            PDFChunk(page=0, chunk_index=0, text="Generative AI creates original text, images, audio, and code."),
        ],
    }
    monkeypatch.setattr(ingest_mod, "extract_pdf_chunks", lambda p, **_: fake_chunks[Path(p).resolve()])
    from bitdb_sdk import cli as cli_mod
    monkeypatch.setattr(cli_mod, "_has_module", lambda name: name == "pymupdf" or __import__("importlib").util.find_spec(name) is not None)

    app = create_app(ServerConfig(data_dir=tmp_path / "srv_data", embedder=HashEmbeddingFunction(dimension=64)))

    with TestClient(app) as tc:
        http_client = HttpClient(http_client=tc)

        # Thin client: embedding_function=None -> server embeds everything
        assert cli_main(["-c", "single_col", "ingest", str(f1)], client_override=http_client) == 0
        assert cli_main(["-c", "kb", "ingest", str(pdf_dir)], client_override=http_client) == 0
        out = capsys.readouterr().out
        assert "server-side embedding" in out
        assert "2/2 PDFs ingested" in out

        assert cli_main(["-c", "kb", "--top-k", "1", "--json", "query", "generative ai text code"], client_override=http_client) == 0
        assert "genai.pdf" in capsys.readouterr().out

        assert cli_main(["--json", "collections"], client_override=http_client) == 0
        cols_out = capsys.readouterr().out
        assert '"single_col"' in cols_out and '"kb"' in cols_out

        assert cli_main(["-c", "kb", "stats"], client_override=http_client) == 0
        assert '"active_vectors": 2' in capsys.readouterr().out

        answers = iter(["collections", "generative ai --K 1 --hybrid", "exit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
        assert cli_main(["-c", "kb", "repl"], client_override=http_client) == 0
        assert "ai/genai.pdf" in capsys.readouterr().out


def test_repl_flag_parsing_and_server_cli_args():
    q, k, probes, hybrid, alpha, where, j = _parse_repl_query_flags(
        'what is genai --K 8 --probes 16 --hybrid --alpha 0.6 --where \'{"page": 0}\' --json',
        default_k=5,
        default_probes=0,
        default_hybrid=False,
        default_alpha=0.7,
        default_json=False,
    )
    assert q == "what is genai"
    assert k == 8
    assert probes == 16
    assert hybrid is True
    assert alpha == pytest.approx(0.6)
    assert where == {"page": 0}
    assert j is True

    assert build_parser().parse_args([]).collection == "cli"

    srv_args = build_server_parser().parse_args(
        ["--host", "127.0.0.1", "--port", "9001", "--data-dir", "./custom", "--device", "igpu", "--no-embedder", "--require-embedder"]
    )
    assert srv_args.host == "127.0.0.1"
    assert srv_args.port == 9001
    assert srv_args.data_dir == "./custom"
    assert srv_args.device == "igpu"
    assert srv_args.no_embedder is True
    assert srv_args.require_embedder is True


def test_server_fail_fast_404_concurrent_embed_lock_and_graceful_fallback(tmp_path: Path, monkeypatch):
    import concurrent.futures
    import threading
    import time

    from bitdb_server import app as app_mod

    # 1. Verify Docker-safe fallback when embedder is unavailable and require_embedder=False
    monkeypatch.setattr(app_mod, "AutoEmbeddingFunction", lambda device=None: (_ for _ in ()).throw(RuntimeError("no ml")))
    app_vec_only = create_app(ServerConfig(data_dir=tmp_path / "vec_only", enable_embedder=True, require_embedder=False))
    with TestClient(app_vec_only) as tc:
        r = tc.get("/readyz")
        assert r.status_code == 200
        assert r.json()["embedder"] == {"enabled": False}

    # 2. Verify fail-fast 404 before embedding + thread-safe serialization of embedder calls
    active_calls = 0
    max_concurrent = 0
    call_count = 0
    guard = threading.Lock()
    inner = HashEmbeddingFunction(dimension=16)

    class _TrackedEmbedder:
        dimension = 16
        backend = "tracked"
        device_name = "cpu"

        def __call__(self, texts):
            nonlocal active_calls, max_concurrent, call_count
            with guard:
                active_calls += 1
                call_count += 1
                max_concurrent = max(max_concurrent, active_calls)
            time.sleep(0.01)
            try:
                return inner(texts)
            finally:
                with guard:
                    active_calls -= 1

    app = create_app(ServerConfig(data_dir=tmp_path / "tracked_srv", embedder=_TrackedEmbedder()))
    with TestClient(app) as tc:
        # Missing collection must 404 without invoking embedder
        r404 = tc.post("/v1/collections/missing/query", json={"query_text": "hello"})
        assert r404.status_code == 404
        assert call_count == 0

        assert tc.post("/v1/collections", json={"name": "c1", "metric": "cosine"}).status_code == 201
        assert tc.post(
            "/v1/collections/c1/upsert",
            json={"ids": ["x1"], "documents": ["nvme columnar vector search"]},
        ).status_code == 200

        def _query_one(q: str) -> int:
            return tc.post("/v1/collections/c1/query", json={"query_text": q, "top_k": 1}).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(_query_one, ["nvme", "columnar", "vector", "search"]))
        assert all(s == 200 for s in statuses)
        assert max_concurrent == 1


def test_migrate_prototype4_datastorage(tmp_path: Path):
    import struct
    import numpy as np
    from bitdb_sdk import migrate_datastorage

    ds = tmp_path / "DataStorage"
    ds.mkdir()

    # Build doc_catalog.bin (1 active doc, 1 deleted doc)
    cat_hdr = struct.pack("<II", 2, 1)
    d0 = struct.pack("<IIQIIQQ216s", 0, 1, 0, 1, 0, 100, 100, b"active_paper.pdf")
    d1 = struct.pack("<IIQIIQQ216s", 1, 1, 0, 1, 1, 100, 100, b"deleted_paper.pdf")
    (ds / "doc_catalog.bin").write_bytes(cat_hdr + d0 + d1)

    # Build pdf_text.bin
    p0_bytes = b"DiskANN uses Vamana graph indexing on SSDs for billion-scale search."
    p1_bytes = b"Deleted passage should be skipped."
    (ds / "pdf_text.bin").write_bytes(p0_bytes + p1_bytes)

    # Build 128 KB chunk_store.bin extent with 2 records (1 active, 1 deleted)
    extent = bytearray(131072)
    struct.pack_into("<IIII", extent, 0, 0, 2, 0, 0)
    vec0 = np.zeros(384, dtype=np.int8)
    vec0[0] = 100
    vec1 = np.zeros(384, dtype=np.int8)
    vec1[1] = 100
    extent[14096 : 14096 + 384] = vec0.tobytes()
    extent[14096 + 384 : 14096 + 768] = vec1.tobytes()
    meta_off = 14096 + 283 * 384
    struct.pack_into("<QIIIII", extent, meta_off, 0, len(p0_bytes), 0, 0, 0, 0)
    struct.pack_into("<QIIIII", extent, meta_off + 28, len(p0_bytes), len(p1_bytes), 1, 0, 0, 0)
    (ds / "chunk_store.bin").write_bytes(bytes(extent))

    with PersistentClient(tmp_path / "v5_db") as client:
        res = migrate_datastorage(client, ds, collection_name="migrated", batch_size=10)
        assert res.documents_active == 1
        assert res.chunks_migrated == 1
        assert res.collection_vectors == 1
        qvec = [1.0] + [0.0] * 383
        hits = client.get_collection("migrated").query(query_embedding=qvec, top_k=1)["hits"]
        assert len(hits) == 1
        assert "DiskANN" in hits[0]["document"]
