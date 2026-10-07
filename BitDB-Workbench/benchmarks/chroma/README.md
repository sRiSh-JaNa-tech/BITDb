# ChromaDB Fair Local Benchmark

This directory is an isolated experiment. It is intentionally **not registered** in
the main industry shootout.

The test compares a local ChromaDB `PersistentClient` against an exact ground truth
using the same BitDB corpus, precomputed embeddings, query set, cosine metric, and
exact chunk identity (`text_offset`). Chroma's embedding function is disabled so
embedding-model latency is not mixed into vector retrieval latency.

## Install

From `BitDB-Workbench`:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r benchmarks\chroma\requirements-chroma.txt
```

## Run

```powershell
& .\.venv\Scripts\python.exe benchmarks\chroma\run_chroma_fair_test.py `
  --index-dir benchmarks\chroma\data\persistent `
  --output benchmarks\chroma\output\chroma_fair_test.json `
  --queries 20 `
  --top-k 10
```

Use a new `--index-dir` for each corpus scale or delete the old directory before
rebuilding. The script does not alter `industry_shootout.py` or adapter discovery.

## Measurements

The output records build time, persistent index size, absolute and delta RSS, cold
open time, warm query latency, p50/p95/p99 latency, Recall@5, and Recall@10.

The measured query latency excludes embedding generation. Query vectors are created
before the timed Chroma call and supplied through `query_embeddings`.

For publication results, run Chroma and each competing system in separate processes.
Do not compare Chroma's local RSS directly with Pinecone's service memory: Pinecone is
a remote managed deployment and requires separate network, service-cost, and
end-to-end latency reporting.
