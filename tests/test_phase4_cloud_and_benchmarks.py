"""Phase 4 Integration Tests: Object-Storage Tiering/PITR, Sharded Cluster + Replica Failover/Healing, and Production Benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.production_benchmark import run_benchmark
from bitdb_cloud import LocalObjectStore, ShardNode, ShardedCluster, TieredStorageManager
from bitdb_sdk import PersistentClient


def test_object_storage_tiering_pitr_and_tamper_detection(tmp_path: Path):
    obj_store = LocalObjectStore(tmp_path / "s3_bucket")
    tier = TieredStorageManager(obj_store, namespace="prod")

    src_dir = tmp_path / "node_src"
    dst_dir = tmp_path / "node_dst"

    with PersistentClient(src_dir) as src:
        col = src.create_collection("kb", dimension=8, metric="cosine", wal_compact_threshold=0)
        col.upsert(ids=["k1", "k2"], embeddings=[[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
        snap1 = tier.push_backup(src, "kb", snapshot_id="t1")
        assert snap1["active_vectors"] == 2

        col.upsert(ids=["k3"], embeddings=[[0, 0, 1, 0, 0, 0, 0, 0]])
        snap2 = tier.push_backup(src, "kb", snapshot_id="t2")
        assert snap2["active_vectors"] == 3

        backups = tier.list_backups("kb")
        assert [b["snapshot_id"] for b in backups] == ["t1", "t2"]

    # Point-in-Time Restore to a fresh node (restore t1 and t2 separately)
    with PersistentClient(dst_dir) as dst:
        st1 = tier.restore_backup(dst, "kb", "t1", target_collection="kb_at_t1")
        st2 = tier.restore_backup(dst, "kb", "t2", target_collection="kb_at_t2")
        assert st1["active_vectors"] == 2
        assert st2["active_vectors"] == 3

        # Tamper with an object in S3 store -> SHA-256 verification must reject restore!
        first_file_key = next(iter(snap2["files"].values()))["key"]
        obj_store.put_object(first_file_key, b"CORRUPTED_OBJECT_BYTES")
        with pytest.raises(ValueError, match="Integrity check failed"):
            tier.restore_backup(dst, "kb", "t2", target_collection="kb_corrupt")


def test_sharded_cluster_scatter_gather_failover_and_healing(tmp_path: Path):
    rng = np.random.default_rng(123)
    dim = 32
    n_vecs = 200
    vecs = rng.normal(0.0, 1.0, size=(n_vecs, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    ids = [f"doc_{i}" for i in range(n_vecs)]

    clients = [PersistentClient(tmp_path / f"node_{i}") for i in range(3)]
    nodes = [ShardNode(node_id=f"node-{i}", client=c) for i, c in enumerate(clients)]
    cluster = ShardedCluster(nodes=nodes, num_shards=4, replication_factor=2)

    try:
        cluster.create_collection("global_idx", dimension=dim, metric="cosine", wal_compact_threshold=0)
        res_up = cluster.upsert("global_idx", ids=ids, embeddings=vecs.tolist(), min_quorum=2)
        assert res_up["upserted"] == n_vecs
        assert all(acks == 2 for acks in res_up["shard_acks"].values())

        cluster.compact("global_idx", recalibrate_hyperplanes=False)
        health = cluster.cluster_health("global_idx")
        assert health["total_vectors"] == n_vecs

        # Verify scatter-gather Top-5 matches exact single-node NumPy ground truth
        q = vecs[17] + rng.normal(0.0, 0.02, size=(dim,)).astype(np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = vecs @ q
        gt_top5 = [f"doc_{i}" for i in np.argsort(-scores)[:5].tolist()]

        qres = cluster.query("global_idx", query_embedding=q.tolist(), top_k=5)
        assert [h["id"] for h in qres["hits"]] == gt_top5

        # Simulate node-0 outage -> automatic failover to healthy replicas must preserve 100% recall!
        nodes[0].healthy = False
        qres_failover = cluster.query("global_idx", query_embedding=q.tolist(), top_k=5)
        assert [h["id"] for h in qres_failover["hits"]] == gt_top5
        assert "node-0" not in qres_failover["cluster_stats"]["serving_nodes"].values()

        # Write new record while node-0 is down (quorum=1), then heal node-0 replica via snapshot!
        extra_vec = np.ones(dim, dtype=np.float32) / np.sqrt(dim)
        cluster.upsert("global_idx", ids=["during_outage"], embeddings=[extra_vec.tolist()], min_quorum=1)
        target_shard = cluster.ring.shard_for_id("during_outage")
        if any(n.node_id == "node-0" for n in cluster.placement[target_shard]):
            cluster.heal_replica("global_idx", target_shard, "node-0")
            cname = f"global_idx__s{target_shard}"
            assert len(nodes[0].client.get_collection(cname).get(["during_outage"])) == 1
    finally:
        cluster.close()
        for c in clients:
            c.close()


def test_reproducible_production_benchmark_runner():
    report = run_benchmark(
        num_vectors=1000,
        dim=64,
        num_queries=25,
        top_k=10,
        quantization="float32",
        metric="cosine",
    )
    assert report["storage"]["active_vectors"] == 1000
    assert report["search_unfiltered"]["recall_at_k_mean"] >= 0.99
    assert report["search_unfiltered"]["qps"] > 0.0
    assert report["ingestion"]["vectors_per_sec"] > 0.0
