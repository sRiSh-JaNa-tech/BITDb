"""Unified BitDB CLI & Interactive REPL (`bitdb` command).

In default HTTP mode (`--url`), `bitdb` acts as a lightweight thin client:
plain-text queries, documents, and PDFs are sent to `bitdb-server`, which
performs hardware-accelerated embedding on the server side.

In standalone embedded mode (`--data-dir`), `bitdb` opens the database in-process
and runs embeddings locally via `AutoEmbeddingFunction`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx

from .client import BitDBError, HttpClient, PersistentClient
from .embeddings import AutoEmbeddingFunction, EmbeddingFunction
from .ingest import PDFIngestor, collect_pdf_files, ensure_collection
from .migrate import migrate_datastorage

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ClientType = Union[HttpClient, PersistentClient]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _maybe_reexec_for_deps(command: Optional[str], data_dir: Optional[str], argv: Optional[Sequence[str]]) -> None:
    """Bridges to the project's ML/server venv only when local ML or server packages are needed."""
    if argv is not None or os.environ.get("BITDB_CLI_REEXEC") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return

    cmd = command or "repl"
    needs_local_ml = bool(data_dir) and cmd in ("ingest", "query", "repl")
    needs_server = cmd == "serve"
    if not (needs_local_ml or needs_server):
        return

    if needs_server and _has_module("fastapi") and _has_module("uvicorn") and (
        _has_module("openvino") or _has_module("sentence_transformers")
    ):
        return
    if needs_local_ml and (_has_module("openvino") or _has_module("sentence_transformers")):
        return

    venv_py = _repo_root() / "BitDB" / "bitdb" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        venv_py = _repo_root() / "BitDB" / "bitdb" / "bin" / "python"
    if venv_py.is_file() and venv_py.resolve() != Path(sys.executable).resolve():
        env = dict(os.environ)
        env["BITDB_CLI_REEXEC"] = "1"
        rc = subprocess.call([str(venv_py), "-m", "bitdb_sdk.cli", *sys.argv[1:]], env=env)
        raise SystemExit(rc)


def _check_server_ready(base_url: str, timeout: float = 3.0) -> Dict[str, Any]:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/readyz", timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"Server returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()
    except httpx.HTTPError as exc:
        raise ConnectionError(
            f"Could not connect to bitdb-server at {base_url} ({exc}).\n"
            "Start the server in another terminal:\n"
            "  bitdb-server   (or: bitdb serve)\n"
            "Or pass --data-dir ./bitdb_data to run without a server."
        ) from exc


def _open_client(args: argparse.Namespace) -> Tuple[ClientType, str, Dict[str, Any]]:
    if getattr(args, "data_dir", None):
        data_path = Path(args.data_dir)
        client = PersistentClient(data_path)
        return client, f"embedded:{data_path}", {}

    ready = _check_server_ready(args.url)
    client = HttpClient(
        base_url=args.url,
        api_key=args.api_key,
        tenant=args.tenant,
        timeout=120.0,
    )
    emb = ready.get("embedder") or {}
    emb_label = emb.get("backend", "disabled") if emb.get("enabled") else "disabled"
    label = f"{args.url} (engine v{ready.get('engine_version', '?')}, embedder={emb_label})"
    return client, label, ready


def _print_collections(client: ClientType) -> None:
    cols = client.list_collections()
    if not cols:
        print("[BitDB] No collections found.")
        return
    print("\nCollections:")
    for c in cols:
        mb = c.get("disk_bytes", 0) / (1024 * 1024)
        print(
            f"  - {c['name']} | vectors={c.get('active_vectors', 0)} | "
            f"dim={c.get('dimension')} | metric={c.get('metric')} | "
            f"quant={c.get('quantization')} | disk={mb:.2f} MB"
        )
    print()


def _format_query_results(
    query_text: str,
    collection_name: str,
    res: Dict[str, Any],
    roundtrip_ms: float,
    client_emb_ms: float,
    embedder_label: str,
    probes: int,
) -> None:
    hits = res.get("hits", [])
    stats = res.get("stats", {})

    print()
    print("=" * 66)
    print(f'  TOP {len(hits)} RESULTS for: "{query_text}" (collection={collection_name})')
    print("=" * 66)

    if not hits:
        print("  (No matching results found. Check that the collection has ingested documents.)")
    else:
        for rank, hit in enumerate(hits, start=1):
            meta = hit.get("metadata") or {}
            source = meta.get("source") or meta.get("paper") or hit.get("id", "unknown")
            page = meta.get("page", "-")
            score = hit.get("score", 0.0)
            dist = hit.get("distance", 0.0)
            doc = (hit.get("document") or "").strip()

            print()
            print(f"  +-- Rank {rank} -----------------------------------------")
            print(f"  |  Score    : {score:.4f} (Distance: {dist:.4f})")
            print(f"  |  Source   : {source}")
            print(f"  |  Page     : {page}  |  ID: {hit.get('id', '')}")
            print(f'  |  Passage  : "{doc}"')
            print("  +------------------------------------------------------")

    server_emb_ms = float(stats.get("embed_ms", 0.0) or 0.0)
    emb_ms = client_emb_ms if client_emb_ms > 0 else server_emb_ms

    print()
    print("  +-- LATENCY & I/O PROFILE ----------------------------+")
    print(f"  |  Query Embedding : {emb_ms:.2f} ms ({embedder_label})")
    print(f"  |  Engine Search   : {stats.get('total_ms', 0.0):.2f} ms (Total roundtrip: {roundtrip_ms:.2f} ms)")
    print(f"  |  Partitions      : {stats.get('partitions_probed', 0)} probed (probes={probes})")
    print(
        f"  |  Extents         : {stats.get('extents_read', 0)} read, "
        f"{stats.get('extents_pruned_wand', 0)} WAND-pruned, "
        f"{stats.get('cache_hits', 0)} cache hits"
    )
    print(
        f"  |  Scored / Read   : {stats.get('candidates_scored', 0)} candidates, "
        f"{stats.get('bytes_read', 0) / 1024.0:.2f} KB disk I/O"
    )
    print("  +-----------------------------------------------------+")
    print()


def _execute_query(
    client: ClientType,
    embedder: Optional[EmbeddingFunction],
    embedder_label: str,
    collection_name: str,
    query_text: str,
    top_k: int = 5,
    probes: int = 0,
    hybrid: bool = False,
    hybrid_alpha: float = 0.7,
    where: Optional[Dict[str, Any]] = None,
    json_output: bool = False,
) -> Dict[str, Any]:
    client_emb_ms = 0.0
    t_req0 = time.perf_counter()
    col = client.get_collection(collection_name)

    if isinstance(client, HttpClient) and embedder is None:
        res = col.query(
            query_text=query_text,
            top_k=top_k,
            probes=probes,
            where=where,
            hybrid=hybrid,
            hybrid_alpha=hybrid_alpha,
        )
    else:
        assert embedder is not None
        t_emb0 = time.perf_counter()
        qvec = embedder([query_text])[0]
        client_emb_ms = (time.perf_counter() - t_emb0) * 1000.0
        res = col.query(
            query_embedding=qvec,
            top_k=top_k,
            probes=probes,
            where=where,
            text_query=query_text if hybrid else None,
            hybrid_alpha=hybrid_alpha,
        )

    roundtrip_ms = (time.perf_counter() - t_req0) * 1000.0

    if json_output:
        print(json.dumps(res, indent=2))
    else:
        _format_query_results(query_text, collection_name, res, roundtrip_ms, client_emb_ms, embedder_label, probes)
    return res


def _execute_ingest(
    client: ClientType,
    embedder: Optional[EmbeddingFunction],
    collection_name: str,
    raw_path: str,
    batch_size: int = 64,
    metric: str = "cosine",
    quantization: str = "int8",
    compact: bool = True,
) -> None:
    cleaned = raw_path.strip().strip('"').strip("'")
    target = Path(cleaned).expanduser()

    # Pure thin-client fallback: if PyMuPDF is absent locally, upload raw PDFs to server /ingest_pdf
    if isinstance(client, HttpClient) and embedder is None and not (_has_module("pymupdf") or _has_module("fitz")):
        pdfs = collect_pdf_files(target)
        if not pdfs:
            print(f"[Ingest] No .pdf files found under '{cleaned}'.")
            return
        col = ensure_collection(client, collection_name, metric=metric, quantization=quantization)
        base_root = target.parent if target.is_file() else target
        t0 = time.perf_counter()
        total_chunks = 0
        ingested = 0
        print(f"[Ingest] Uploading {len(pdfs)} PDF(s) to server -> collection '{collection_name}'...")
        for idx, pdf_path in enumerate(pdfs, start=1):
            rel = str(pdf_path.relative_to(base_root)).replace("\\", "/")
            resp = col.ingest_pdf(pdf_path, source=rel, batch_size=batch_size, compact=False)
            c = int(resp.get("chunks_upserted", 0))
            if c > 0:
                ingested += 1
                total_chunks += c
                print(f"  [{idx}/{len(pdfs)}] OK   {rel} ({c} chunks)")
            else:
                print(f"  [{idx}/{len(pdfs)}] SKIP {rel} (no extractable text)")
        if compact and total_chunks > 0:
            col.compact(recalibrate_hyperplanes=True)
        stats = col.stats()
        print(
            f"[Ingest] Complete in {time.perf_counter() - t0:.2f}s: "
            f"{ingested}/{len(pdfs)} PDFs ingested, {total_chunks} chunks upserted. "
            f"Collection total: {stats.get('active_vectors', 0)} vectors."
        )
        return

    ingestor = PDFIngestor(client=client, embedding_function=embedder, batch_size=batch_size)

    def on_file(idx: int, total: int, rel: str, num_chunks: int, err: Optional[str]) -> None:
        if err:
            print(f"  [{idx}/{total}] SKIP {rel} ({err})")
        else:
            print(f"  [{idx}/{total}] OK   {rel} ({num_chunks} chunks)")

    mode_label = "server-side embedding" if (isinstance(client, HttpClient) and embedder is None) else "local embedding"
    print(f"[Ingest] Scanning '{cleaned}' -> collection '{collection_name}' ({mode_label}, batch_size={batch_size})...")
    result = ingestor.ingest(
        source=cleaned,
        collection_name=collection_name,
        metric=metric,
        quantization=quantization,
        compact=compact,
        on_file=on_file,
    )
    if result.files_found == 0:
        print(f"[Ingest] No .pdf files found under '{cleaned}'.")
        return

    print(
        f"[Ingest] Complete in {result.elapsed_seconds:.2f}s: "
        f"{result.files_ingested}/{result.files_found} PDFs ingested "
        f"({result.files_skipped} skipped), {result.chunks_upserted} chunks upserted. "
        f"Collection total: {result.collection_vectors} vectors."
    )


def _execute_migrate(
    client: ClientType,
    collection_name: str,
    datastorage_dir: Optional[str] = None,
    batch_size: int = 1000,
    metric: str = "cosine",
    quantization: str = "int8",
    compact: bool = True,
) -> None:
    src = Path(datastorage_dir).expanduser() if datastorage_dir else (_repo_root() / "BitDB" / "DataStorage")
    print(f"[Migrate] Reading Prototype-4 DataStorage at '{src}' -> collection '{collection_name}'...")

    def on_batch(total_so_far: int, _batch_len: int) -> None:
        print(f"  [Migrate] Upserted {total_so_far} chunks...", flush=True)

    res = migrate_datastorage(
        client=client,
        datastorage_dir=src,
        collection_name=collection_name,
        metric=metric,
        quantization=quantization,
        batch_size=batch_size,
        compact=compact,
        on_batch=on_batch,
    )
    print(
        f"[Migrate] Complete in {res.elapsed_seconds:.2f}s: "
        f"{res.documents_active} active docs, {res.chunks_migrated} chunks migrated. "
        f"Collection total: {res.collection_vectors} vectors."
    )


def _parse_repl_query_flags(
    raw_line: str,
    default_k: int,
    default_probes: int,
    default_hybrid: bool,
    default_alpha: float,
    default_json: bool,
) -> Tuple[str, int, int, bool, float, Optional[Dict[str, Any]], bool]:
    try:
        tokens = shlex.split(raw_line, posix=False)
    except ValueError:
        tokens = raw_line.split()

    query_parts: List[str] = []
    top_k = default_k
    probes = default_probes
    hybrid = default_hybrid
    alpha = default_alpha
    where: Optional[Dict[str, Any]] = None
    json_out = default_json

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low in ("--k", "-k") and i + 1 < len(tokens):
            top_k = max(1, int(tokens[i + 1]))
            i += 2
        elif low == "--probes" and i + 1 < len(tokens):
            probes = max(0, int(tokens[i + 1]))
            i += 2
        elif low == "--hybrid":
            hybrid = True
            i += 1
        elif low == "--dense":
            hybrid = False
            i += 1
        elif low == "--json":
            json_out = True
            i += 1
        elif low == "--alpha" and i + 1 < len(tokens):
            alpha = max(0.0, min(1.0, float(tokens[i + 1])))
            i += 2
        elif low == "--where" and i + 1 < len(tokens):
            where = json.loads(tokens[i + 1].strip("'\""))
            i += 2
        else:
            query_parts.append(tok)
            i += 1

    return " ".join(query_parts).strip(), top_k, probes, hybrid, alpha, where, json_out


def _print_repl_help() -> None:
    print(
        "\nREPL Commands:\n"
        "  <question>                  Run semantic search against the active collection\n"
        "    Inline options:           --K N  --probes N  --hybrid  --dense  --alpha 0.7  --json\n"
        "                              --where '{\"filename\": \"paper.pdf\"}'\n"
        "  ingest <pdf_or_folder>      Ingest a single PDF or directory of PDFs\n"
        "  migrate [datastorage_dir]   Migrate Prototype-4 DataStorage into active collection\n"
        "  use <collection>            Switch active collection (creates if missing)\n"
        "  collections | list          List collections\n"
        "  stats                       Show active collection stats\n"
        "  compact                     Compact & recalibrate hyperplanes\n"
        "  delete <collection>         Delete a collection\n"
        "  help | ?                    Show this help\n"
        "  exit | quit | q             Exit REPL\n"
    )


def interactive_repl(
    client: ClientType,
    embedder: Optional[EmbeddingFunction],
    embedder_label: str,
    endpoint_label: str,
    collection_name: str,
    top_k: int,
    probes: int,
    hybrid: bool,
    hybrid_alpha: float,
    batch_size: int,
    json_output: bool,
) -> None:
    """Runs the interactive `bitdb(<collection>)>` command shell."""
    active_col = collection_name
    print(f"\n[BitDB Interactive Shell] Target={endpoint_label} | Collection='{active_col}'")
    print("Type a question, 'ingest <pdf_or_dir>', 'collections', or 'help' ('exit' to quit).")

    while True:
        try:
            line = input(f"bitdb({active_col})> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        low = line.lower()

        if low in ("exit", "quit", "q"):
            break
        if low in ("help", "?"):
            _print_repl_help()
            continue
        if low in ("collections", "list", "ls"):
            try:
                _print_collections(client)
            except BitDBError as exc:
                print(f"[Error] {exc}")
            continue
        if low == "stats":
            try:
                print(json.dumps(client.get_collection(active_col).stats(), indent=2))
            except BitDBError as exc:
                print(f"[Error] {exc}")
            continue
        if low == "compact":
            try:
                print(f"[BitDB] Compacting '{active_col}' and recalibrating hyperplanes...")
                client.get_collection(active_col).compact(recalibrate_hyperplanes=True)
                st = client.get_collection(active_col).stats()
                print(f"[BitDB] Compacted: {st.get('active_vectors')} vectors across {st.get('num_extents')} extents.")
            except BitDBError as exc:
                print(f"[Error] {exc}")
            continue
        if low.startswith("use "):
            target_col = line[4:].strip()
            if target_col:
                try:
                    dim = embedder.dimension if embedder is not None else None
                    ensure_collection(client, target_col, dimension=dim, metric="cosine", quantization="int8")
                    active_col = target_col
                    print(f"[BitDB] Active collection switched to '{active_col}'.")
                except BitDBError as exc:
                    print(f"[Error] {exc}")
            continue
        if low.startswith("delete "):
            target_col = line[7:].strip()
            if target_col:
                try:
                    client.delete_collection(target_col)
                    print(f"[BitDB] Deleted collection '{target_col}'.")
                except BitDBError as exc:
                    print(f"[Error] {exc}")
            continue
        if low == "migrate" or low.startswith("migrate "):
            raw_dir = line[7:].strip().strip('"').strip("'") if len(line) > 7 else ""
            try:
                _execute_migrate(
                    client=client,
                    collection_name=active_col,
                    datastorage_dir=raw_dir or None,
                )
            except Exception as exc:
                print(f"[Migrate Error] {exc}")
            continue
        if low.startswith("ingest "):
            raw_path = line[7:].strip()
            if not raw_path:
                print("Usage: ingest <path_to_pdf_or_directory>")
                continue
            try:
                _execute_ingest(
                    client=client,
                    embedder=embedder,
                    collection_name=active_col,
                    raw_path=raw_path,
                    batch_size=batch_size,
                )
            except Exception as exc:
                print(f"[Ingest Error] {exc}")
            continue

        try:
            q_text, q_k, q_probes, q_hybrid, q_alpha, q_where, q_json = _parse_repl_query_flags(
                line, top_k, probes, hybrid, hybrid_alpha, json_output
            )
            if not q_text:
                continue
            _execute_query(
                client=client,
                embedder=embedder,
                embedder_label=embedder_label,
                collection_name=active_col,
                query_text=q_text,
                top_k=q_k,
                probes=q_probes,
                hybrid=q_hybrid,
                hybrid_alpha=q_alpha,
                where=q_where,
                json_output=q_json,
            )
        except Exception as exc:
            print(f"[Query Error] {exc}")


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="bitdb",
        description="Unified BitDB CLI: start server, ingest PDFs/directories, and send plain-text queries.",
    )
    parser.add_argument("--version", action="version", version=f"bitdb {__version__}")
    parser.add_argument("--url", default=os.environ.get("BITDB_URL", "http://127.0.0.1:8000"), help="bitdb-server URL")
    parser.add_argument("--data-dir", default=None, help="Use embedded storage directory directly (no server needed)")
    parser.add_argument("--api-key", default=os.environ.get("BITDB_API_KEY"), help="Optional API key / Bearer token")
    parser.add_argument("--tenant", default=os.environ.get("BITDB_TENANT"), help="Optional tenant namespace")
    parser.add_argument("-c", "--collection", default="cli", help="Target collection name (default: cli)")
    parser.add_argument("--device", default=None, help="Embedding device override (embedded/serve): cuda, igpu, cpu")
    parser.add_argument("--top-k", type=int, default=5, help="Default top-k results (default: 5)")
    parser.add_argument("--probes", type=int, default=0, help="Partitions to probe (0 = adaptive/all with WAND pruning)")
    parser.add_argument("--hybrid", action="store_true", help="Enable hybrid BM25 + dense search")
    parser.add_argument("--alpha", type=float, default=0.7, help="Hybrid RRF dense weight (0..1)")
    parser.add_argument("--batch-size", type=int, default=64, help="Upsert batch size during ingestion")
    parser.add_argument("--json", action="store_true", help="Output query/stats responses as JSON")

    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start bitdb-server HTTP/REST daemon")
    p_serve.add_argument("--host", default=os.environ.get("BITDB_HOST", "0.0.0.0"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("BITDB_PORT", "8000")))
    p_serve.add_argument("--server-data-dir", default=os.environ.get("BITDB_DATA_DIR", "./bitdb_data"))
    p_serve.add_argument("--no-embedder", action="store_true", help="Run server without loading an embedding model")
    p_serve.add_argument("--rate-limit-rps", type=float, default=float(os.environ.get("BITDB_RATE_LIMIT_RPS", "0")))
    p_serve.add_argument("--rate-limit-burst", type=int, default=int(os.environ.get("BITDB_RATE_LIMIT_BURST", "0")))
    p_serve.add_argument("--log-level", default=os.environ.get("BITDB_LOG_LEVEL", "info"))

    p_ing = sub.add_parser("ingest", help="Ingest a PDF file or directory of PDFs")
    p_ing.add_argument("path", help="Path to a .pdf file or directory containing PDFs")
    p_ing.add_argument("--metric", default="cosine", choices=["cosine", "dot", "l2"])
    p_ing.add_argument("--quantization", default="int8", choices=["float32", "int8"])
    p_ing.add_argument("--no-compact", action="store_true", help="Skip compaction after ingestion")

    p_mig = sub.add_parser("migrate", help="Migrate Prototype-4 DataStorage into a v5.0 collection")
    p_mig.add_argument("path", nargs="?", default=None, help="Path to DataStorage directory (default: BitDB/DataStorage)")
    p_mig.add_argument("--metric", default="cosine", choices=["cosine", "dot", "l2"])
    p_mig.add_argument("--quantization", default="int8", choices=["float32", "int8"])
    p_mig.add_argument("--no-compact", action="store_true", help="Skip compaction after migration")

    p_qry = sub.add_parser("query", help="Run a single plain-text query and exit")
    p_qry.add_argument("text", help="Plain-text query")
    p_qry.add_argument("--where", default=None, help="Optional JSON metadata filter")

    sub.add_parser("collections", help="List collections")
    sub.add_parser("stats", help="Show active collection statistics")
    sub.add_parser("compact", help="Compact active collection & recalibrate hyperplanes")
    p_del = sub.add_parser("delete-collection", help="Delete a collection")
    p_del.add_argument("name", nargs="?", default=None, help="Collection name (defaults to --collection)")

    sub.add_parser("repl", help="Start interactive CMD prompt (default)")
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    embedding_function: Optional[EmbeddingFunction] = None,
    client_override: Optional[ClientType] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _maybe_reexec_for_deps(args.command, args.data_dir, argv)

    if args.command == "serve":
        from bitdb_server.app import main as server_main

        server_argv = [
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--data-dir",
            args.server_data_dir,
            "--rate-limit-rps",
            str(args.rate_limit_rps),
            "--rate-limit-burst",
            str(args.rate_limit_burst),
            "--log-level",
            args.log_level,
        ]
        if args.device:
            server_argv.extend(["--device", args.device])
        if args.no_embedder:
            server_argv.append("--no-embedder")
        server_main(server_argv)
        return 0

    try:
        if client_override is not None:
            client: ClientType = client_override
            endpoint_label = "custom-client"
            ready_info: Dict[str, Any] = {}
        else:
            client, endpoint_label, ready_info = _open_client(args)
    except Exception as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "collections":
            if args.json:
                print(json.dumps(client.list_collections(), indent=2))
            else:
                _print_collections(client)
            return 0

        if args.command == "stats":
            st = client.get_collection(args.collection).stats()
            print(json.dumps(st, indent=2))
            return 0

        if args.command == "compact":
            client.get_collection(args.collection).compact(recalibrate_hyperplanes=True)
            st = client.get_collection(args.collection).stats()
            print(json.dumps(st, indent=2) if args.json else f"[BitDB] Compacted '{args.collection}': {st.get('active_vectors')} vectors.")
            return 0

        if args.command == "delete-collection":
            target = args.name or args.collection
            client.delete_collection(target)
            print(f"[BitDB] Deleted collection '{target}'.")
            return 0

        print(f"[BitDB] Connected to {endpoint_label}")

        # Embedded mode needs local embeddings; HTTP mode delegates embedding to bitdb-server.
        embedder: Optional[EmbeddingFunction] = embedding_function
        if embedder is not None:
            embedder_label = getattr(embedder, "backend", "custom")
        elif isinstance(client, PersistentClient):
            print("[BitDB] Loading local embedding model...")
            embedder = AutoEmbeddingFunction(device=args.device)
            embedder_label = getattr(embedder, "backend", "unknown")
            print(
                f"[BitDB] Embedder ready: {embedder_label} "
                f"({getattr(embedder, 'device_name', 'unknown')}, dim={embedder.dimension})"
            )
        else:
            srv_emb = ready_info.get("embedder") or {}
            embedder_label = f"server:{srv_emb.get('backend', 'server')}"

        if args.command == "ingest":
            _execute_ingest(
                client=client,
                embedder=embedder,
                collection_name=args.collection,
                raw_path=args.path,
                batch_size=args.batch_size,
                metric=args.metric,
                quantization=args.quantization,
                compact=not args.no_compact,
            )
            return 0

        if args.command == "migrate":
            _execute_migrate(
                client=client,
                collection_name=args.collection,
                datastorage_dir=args.path,
                batch_size=max(args.batch_size, 500),
                metric=args.metric,
                quantization=args.quantization,
                compact=not args.no_compact,
            )
            return 0

        if args.command == "query":
            where_obj = json.loads(args.where) if args.where else None
            _execute_query(
                client=client,
                embedder=embedder,
                embedder_label=embedder_label,
                collection_name=args.collection,
                query_text=args.text,
                top_k=args.top_k,
                probes=args.probes,
                hybrid=args.hybrid,
                hybrid_alpha=args.alpha,
                where=where_obj,
                json_output=args.json,
            )
            return 0

        interactive_repl(
            client=client,
            embedder=embedder,
            embedder_label=embedder_label,
            endpoint_label=endpoint_label,
            collection_name=args.collection,
            top_k=args.top_k,
            probes=args.probes,
            hybrid=args.hybrid,
            hybrid_alpha=args.alpha,
            batch_size=args.batch_size,
            json_output=args.json,
        )
        return 0
    finally:
        if client_override is None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
