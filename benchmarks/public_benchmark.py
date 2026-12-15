"""BitDB vs. HNSW on a public ann-benchmarks dataset.

Uses the standard HDF5 files from https://ann-benchmarks.com (train / test /
neighbors), so results are comparable with published numbers. Default dataset
is GloVe-100 angular: 1,183,514 word vectors, 100 dimensions, cosine.

    curl -LO http://ann-benchmarks.com/glove-100-angular.hdf5
    pip install h5py hnswlib
    python benchmarks/public_benchmark.py --data glove-100-angular.hdf5 --json results.json

For each system it reports index build time, memory the index needs, and for a
sweep of search settings: Recall@10 against the dataset's exact neighbours,
data touched per query and single-thread latency.

Notes on fairness:
- Both run single-threaded queries, one at a time, on the same machine.
- "Data touched" for BitDB is extents read x block size. Whether those reads
  hit the SSD or the OS page cache depends on the machine's free RAM; on a
  laptop with plenty of RAM the whole index file may be cached, so latencies
  are closer to warm-cache numbers.
- HNSW memory is the size of the saved index, which it must hold in RAM.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load(path: str, max_queries: int):
    import h5py

    with h5py.File(path, "r") as f:
        train = np.asarray(f["train"], dtype=np.float32)
        test = np.asarray(f["test"], dtype=np.float32)[:max_queries]
        gt = np.asarray(f["neighbors"])[:max_queries]
        metric = f.attrs.get("distance", "angular")
    if isinstance(metric, bytes):
        metric = metric.decode()
    return train, test, gt, metric


def recall_at(found: list[int], truth: np.ndarray, k: int) -> float:
    return len(set(found[:k]) & set(truth[:k].tolist())) / k


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]


def bench_bitdb(train, test, gt, k, probes_list, cache_mb, quantization="float32"):
    from bitdb_sdk import PersistentClient

    out = {"system": f"BitDB ({quantization})", "runs": []}
    with tempfile.TemporaryDirectory() as td, PersistentClient(td) as client:
        col = client.create_collection(
            "bench", dimension=train.shape[1], metric="cosine", quantization=quantization,
            wal_compact_threshold=0, extent_cache_mb=cache_mb,
        )
        t0 = time.perf_counter()
        step = 50_000
        for s in range(0, len(train), step):
            col.upsert(ids=[str(i) for i in range(s, min(s + step, len(train)))], embeddings=train[s:s + step])
        t_ingest = time.perf_counter() - t0
        t1 = time.perf_counter()
        col.compact(recalibrate_hyperplanes=True)
        t_compact = time.perf_counter() - t1
        st = col.stats()
        block_bytes = st["disk_bytes"] / max(1, st["num_extents"])
        out.update(
            build_s=t_ingest + t_compact, ingest_s=t_ingest, compact_s=t_compact,
            ram_index_mb=st["ram_routing_bytes"] / 1e6, disk_mb=st["disk_bytes"] / 1e6,
            partitions=st["num_partitions"], extents=st["num_extents"],
        )
        print(f"{out['system']}: built in {out['build_s']:.0f}s, {st['num_partitions']} partitions, {st['num_extents']} extents, "
              f"routing RAM {out['ram_index_mb']:.1f} MB, disk {out['disk_mb']:.0f} MB", flush=True)

        for probes in probes_list:
            rec, lat, ext = [], [], []
            for i in range(len(test)):
                t = time.perf_counter()
                r = col.query(query_embedding=test[i], top_k=k, probes=probes)
                lat.append((time.perf_counter() - t) * 1000)
                rec.append(recall_at([int(h["id"]) for h in r["hits"]], gt[i], k))
                ext.append(r["stats"].get("extents_read", 0))
            run = {
                "setting": f"probes={probes or 'default'}",
                "recall": float(np.mean(rec)),
                "mb_touched": float(np.mean(ext)) * block_bytes / 1e6,
                "extents_read": float(np.mean(ext)),
                "pct_index_read": float(np.mean(ext)) / st["num_extents"],
                "p50_ms": pct(lat, 0.5), "p95_ms": pct(lat, 0.95), "p99_ms": pct(lat, 0.99),
                "qps": 1000.0 / float(np.mean(lat)),
            }
            out["runs"].append(run)
            print(f"  {run['setting']:>14}  recall@{k}={run['recall'] * 100:5.1f}%  touched={run['mb_touched']:7.2f} MB "
                  f"({run['pct_index_read'] * 100:4.1f}%)  p50={run['p50_ms']:7.2f}ms  p95={run['p95_ms']:7.2f}ms", flush=True)
    return out


def bench_hnsw(train, test, gt, k, ef_list, M, ef_construction):
    import hnswlib

    out = {"system": f"HNSW (hnswlib, M={M}, efC={ef_construction})", "runs": []}
    idx = hnswlib.Index(space="cosine", dim=train.shape[1])
    t0 = time.perf_counter()
    idx.init_index(max_elements=len(train), M=M, ef_construction=ef_construction, random_seed=1)
    idx.add_items(train, np.arange(len(train)))
    out["build_s"] = time.perf_counter() - t0
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "hnsw.bin"
        idx.save_index(str(p))
        out["ram_index_mb"] = p.stat().st_size / 1e6
    print(f"HNSW: built in {out['build_s']:.0f}s, index RAM {out['ram_index_mb']:.0f} MB", flush=True)

    idx.set_num_threads(1)
    for ef in ef_list:
        idx.set_ef(max(ef, k))
        rec, lat = [], []
        for i in range(len(test)):
            t = time.perf_counter()
            labels, _ = idx.knn_query(test[i:i + 1], k=k)
            lat.append((time.perf_counter() - t) * 1000)
            rec.append(recall_at(labels[0].tolist(), gt[i], k))
        run = {
            "setting": f"ef={ef}",
            "recall": float(np.mean(rec)),
            "p50_ms": pct(lat, 0.5), "p95_ms": pct(lat, 0.95), "p99_ms": pct(lat, 0.99),
            "qps": 1000.0 / float(np.mean(lat)),
        }
        out["runs"].append(run)
        print(f"  {run['setting']:>14}  recall@{k}={run['recall'] * 100:5.1f}%  p50={run['p50_ms']:7.3f}ms  "
              f"p95={run['p95_ms']:7.3f}ms", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="ann-benchmarks HDF5 file")
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--probes", default="4,8,16,32,64,128,0", help="BitDB probe counts; 0 = engine default")
    ap.add_argument("--ef", default="10,20,40,80,160,320", help="HNSW ef_search values")
    ap.add_argument("--hnsw-m", type=int, default=16)
    ap.add_argument("--hnsw-efc", type=int, default=200)
    ap.add_argument("--cache-mb", type=int, default=32, help="BitDB extent cache size")
    ap.add_argument("--quantization", default="float32", choices=["float32", "int8"])
    ap.add_argument("--skip-hnsw", action="store_true")
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    train, test, gt, metric = load(args.data, args.queries)
    print(f"{Path(args.data).name}: {train.shape[0]:,} x {train.shape[1]} ({metric}), {len(test)} queries", flush=True)

    results = {
        "dataset": Path(args.data).name, "num_vectors": int(train.shape[0]), "dim": int(train.shape[1]),
        "metric": metric, "queries": int(len(test)), "top_k": args.top_k,
        "machine": f"{platform.system()} {platform.machine()}",
        "systems": [bench_bitdb(train, test, gt, args.top_k, [int(p) for p in args.probes.split(",")], args.cache_mb,
                                args.quantization)],
    }
    if not args.skip_hnsw:
        results["systems"].append(
            bench_hnsw(train, test, gt, args.top_k, [int(e) for e in args.ef.split(",")], args.hnsw_m, args.hnsw_efc))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
