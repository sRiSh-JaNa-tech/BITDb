"""Recall vs. data read for different probe budgets.

Builds a collection from synthetic clustered embeddings, computes exact top-k
with NumPy, then queries BitDB at several probe counts and reports Recall@k,
extents read, bytes read and latency for each.

    python benchmarks/probe_sweep.py --num-vectors 50000 --noise 0.03

--noise controls how tight the clusters are. Around 0.03 behaves like real
sentence embeddings (clear topical clusters); 0.06 and above in 384 dimensions
is close to uniform random noise, which is a worst case for any ANN index.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bitdb_sdk import PersistentClient  # noqa: E402


def make_data(n: int, q: int, dim: int, clusters: int, noise: float, seed: int):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    def draw(count: int) -> np.ndarray:
        v = centers[rng.integers(0, clusters, count)] + rng.normal(0, noise, (count, dim)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return draw(n), draw(q)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-vectors", type=int, default=50_000)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--clusters", type=int, default=2000)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--quantization", default="float32", choices=["float32", "int8"])
    ap.add_argument("--probes", default="1,2,4,8,16,32,0", help="comma-separated; 0 = engine default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="also write results to this file")
    args = ap.parse_args()

    X, Qv = make_data(args.num_vectors, args.queries, args.dim, args.clusters, args.noise, args.seed)
    k = args.top_k
    truth = np.argsort(-(Qv @ X.T), axis=1)[:, :k]

    results = []
    with tempfile.TemporaryDirectory() as td, PersistentClient(td) as client:
        col = client.create_collection("sweep", dimension=args.dim, metric="cosine", quantization=args.quantization)
        ids = [str(i) for i in range(args.num_vectors)]
        for s in range(0, args.num_vectors, 5000):
            col.upsert(ids=ids[s:s + 5000], embeddings=X[s:s + 5000].tolist())
        t0 = time.perf_counter()
        col.compact(recalibrate_hyperplanes=True)
        compact_s = time.perf_counter() - t0
        st = col.stats()
        print(f"{st['active_vectors']} vectors, {st['num_partitions']} partitions, {st['num_extents']} extents, "
              f"routing RAM {st['ram_routing_bytes'] / 1e6:.2f} MB, compaction {compact_s:.1f}s")

        for probes in [int(p) for p in args.probes.split(",")]:
            rec, lat, ext, byt = [], [], [], []
            for i in range(args.queries):
                t = time.perf_counter()
                r = col.query(query_embedding=Qv[i].tolist(), top_k=k, probes=probes)
                lat.append((time.perf_counter() - t) * 1000)
                got = {int(h["id"]) for h in r["hits"]}
                rec.append(len(got & set(truth[i].tolist())) / k)
                ext.append(r["stats"].get("extents_read", 0))
                byt.append(r["stats"].get("bytes_read", 0))
            lat.sort()
            row = {
                "probes": probes or "default",
                "recall": float(np.mean(rec)),
                "extents_read": float(np.mean(ext)),
                "extents_read_pct": float(np.mean(ext)) / max(1, st["num_extents"]),
                "kb_read": float(np.mean(byt)) / 1024,
                "p50_ms": lat[len(lat) // 2],
                "p95_ms": lat[int(len(lat) * 0.95)],
            }
            results.append(row)
            print(f"probes={str(row['probes']):>8}  recall@{k}={row['recall'] * 100:5.1f}%  "
                  f"extents={row['extents_read']:6.1f} ({row['extents_read_pct'] * 100:4.1f}%)  "
                  f"KB/q={row['kb_read']:8.1f}  p50={row['p50_ms']:6.2f}ms  p95={row['p95_ms']:6.2f}ms")

    if args.json:
        Path(args.json).write_text(json.dumps({"config": vars(args), "stats": st, "results": results}, indent=2))


if __name__ == "__main__":
    main()
