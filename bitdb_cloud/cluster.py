"""Distributed Sharded Cluster Coordinator with Consistent Hashing, Replication & Replica Failover."""

from __future__ import annotations

import bisect
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bitdb_sdk import PersistentClient


class ConsistentHashRing:
    """Virtual-node consistent hash ring mapping vector IDs to shard indices."""

    def __init__(self, num_shards: int, virtual_nodes: int = 64) -> None:
        if num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        self.num_shards = num_shards
        self._ring: List[Tuple[int, int]] = []
        for shard_id in range(num_shards):
            for vn in range(virtual_nodes):
                h = self._hash(f"shard:{shard_id}:vn:{vn}")
                self._ring.append((h, shard_id))
        self._ring.sort(key=lambda x: x[0])
        self._keys = [k for k, _ in self._ring]

    @staticmethod
    def _hash(key: str) -> int:
        return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")

    def shard_for_id(self, record_id: str) -> int:
        h = self._hash(record_id)
        idx = bisect.bisect_left(self._keys, h)
        if idx >= len(self._ring):
            idx = 0
        return self._ring[idx][1]


@dataclass
class ShardNode:
    """A physical/logical storage node hosting shard replicas."""

    node_id: str
    client: PersistentClient
    healthy: bool = True


class ShardedCluster:
    """Pinecone-style sharded & replicated BitDB cluster coordinator.

    - Shards vectors across `num_shards` via consistent hashing on record ID.
    - Replicates every shard across `replication_factor` distinct nodes.
    - Executes parallel scatter-gather top-K search with automatic replica failover.
    - Supports healing/resyncing recovered replicas via atomic snapshot transfer.
    """

    def __init__(
        self,
        nodes: Sequence[ShardNode],
        num_shards: int = 4,
        replication_factor: int = 2,
        max_workers: int = 8,
    ) -> None:
        if not nodes:
            raise ValueError("Cluster requires at least one ShardNode")
        self.nodes: List[ShardNode] = list(nodes)
        self.num_shards = num_shards
        self.replication_factor = min(max(1, replication_factor), len(self.nodes))
        self.ring = ConsistentHashRing(num_shards=num_shards)
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

        # Deterministic shard placement: shard s -> [primary, replica1, ...]
        self.placement: Dict[int, List[ShardNode]] = {}
        n_nodes = len(self.nodes)
        for s in range(num_shards):
            self.placement[s] = [self.nodes[(s + r) % n_nodes] for r in range(self.replication_factor)]

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    @staticmethod
    def _shard_collection_name(collection: str, shard_id: int) -> str:
        return f"{collection}__s{shard_id}"

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        quantization: str = "float32",
        **kwargs: Any,
    ) -> None:
        for s, replicas in self.placement.items():
            cname = self._shard_collection_name(name, s)
            for node in replicas:
                if node.healthy:
                    node.client.create_collection(
                        name=cname,
                        dimension=dimension,
                        metric=metric,
                        quantization=quantization,
                        **kwargs,
                    )

    def upsert(
        self,
        collection: str,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        documents: Optional[Sequence[Optional[str]]] = None,
        min_quorum: int = 1,
    ) -> Dict[str, Any]:
        # Group records by target shard
        grouped: Dict[int, Dict[str, list]] = {}
        for i, rid in enumerate(ids):
            s = self.ring.shard_for_id(rid)
            bucket = grouped.setdefault(s, {"ids": [], "embeddings": [], "metadatas": [], "documents": []})
            bucket["ids"].append(rid)
            bucket["embeddings"].append(embeddings[i])
            bucket["metadatas"].append(metadatas[i] if metadatas is not None else None)
            bucket["documents"].append(documents[i] if documents is not None else None)

        def _write_shard(shard_id: int, bucket: Dict[str, list]) -> Tuple[int, int]:
            cname = self._shard_collection_name(collection, shard_id)
            acks = 0
            for node in self.placement[shard_id]:
                if not node.healthy:
                    continue
                try:
                    col = node.client.get_collection(cname)
                    col.upsert(
                        ids=bucket["ids"],
                        embeddings=bucket["embeddings"],
                        metadatas=bucket["metadatas"] if metadatas is not None else None,
                        documents=bucket["documents"] if documents is not None else None,
                    )
                    acks += 1
                except Exception:
                    continue
            if acks < min_quorum:
                raise RuntimeError(f"Shard {shard_id} failed write quorum: got {acks}, need {min_quorum}")
            return shard_id, acks

        futures = [self._executor.submit(_write_shard, s, b) for s, b in grouped.items()]
        shard_acks = {}
        for f in futures:
            sid, acks = f.result()
            shard_acks[sid] = acks
        return {"upserted": len(ids), "shards_touched": len(grouped), "shard_acks": shard_acks}

    def delete(self, collection: str, ids: Sequence[str]) -> Dict[str, Any]:
        grouped: Dict[int, List[str]] = {}
        for rid in ids:
            grouped.setdefault(self.ring.shard_for_id(rid), []).append(rid)

        for s, shard_ids in grouped.items():
            cname = self._shard_collection_name(collection, s)
            for node in self.placement[s]:
                if node.healthy:
                    node.client.get_collection(cname).delete(shard_ids)
        return {"deleted": len(ids)}

    def compact(self, collection: str, recalibrate_hyperplanes: bool = False) -> None:
        for s, replicas in self.placement.items():
            cname = self._shard_collection_name(collection, s)
            for node in replicas:
                if node.healthy:
                    node.client.get_collection(cname).compact(recalibrate_hyperplanes=recalibrate_hyperplanes)

    def query(
        self,
        collection: str,
        query_embedding: Sequence[float],
        top_k: int = 10,
        probes: int = 0,
        where: Optional[Dict[str, Any]] = None,
        text_query: Optional[str] = None,
        hybrid_alpha: float = 0.7,
        include_vectors: bool = False,
    ) -> Dict[str, Any]:
        """Parallel scatter-gather top-K search across all shards with automatic replica failover."""

        def _query_shard(shard_id: int) -> Tuple[int, str, Dict[str, Any]]:
            cname = self._shard_collection_name(collection, shard_id)
            last_err: Optional[Exception] = None
            for node in self.placement[shard_id]:
                if not node.healthy:
                    continue
                try:
                    col = node.client.get_collection(cname)
                    res = col.query(
                        query_embedding=query_embedding,
                        top_k=top_k,
                        probes=probes,
                        where=where,
                        text_query=text_query,
                        hybrid_alpha=hybrid_alpha,
                        include_vectors=include_vectors,
                    )
                    return shard_id, node.node_id, res
                except Exception as exc:
                    last_err = exc
                    continue
            raise RuntimeError(f"All replicas unavailable for shard {shard_id}: {last_err}")

        futures = [self._executor.submit(_query_shard, s) for s in range(self.num_shards)]
        merged_hits: List[Dict[str, Any]] = []
        serving_nodes: Dict[int, str] = {}
        total_scored = 0
        total_bytes_read = 0

        for f in futures:
            sid, node_id, res = f.result()
            serving_nodes[sid] = node_id
            for h in res.get("hits", []):
                h = dict(h)
                h["shard_id"] = sid
                merged_hits.append(h)
            st = res.get("stats", {})
            total_scored += int(st.get("candidates_scored", 0))
            total_bytes_read += int(st.get("bytes_read", 0))

        merged_hits.sort(key=lambda h: h["score"], reverse=True)
        return {
            "hits": merged_hits[:top_k],
            "cluster_stats": {
                "shards_queried": self.num_shards,
                "serving_nodes": serving_nodes,
                "total_candidates_scored": total_scored,
                "total_bytes_read": total_bytes_read,
            },
        }

    def heal_replica(self, collection: str, shard_id: int, target_node_id: str) -> Dict[str, Any]:
        """Resyncs a lagging/recovered replica from a healthy primary/peer via atomic snapshot."""
        replicas = self.placement[shard_id]
        source = next((n for n in replicas if n.healthy and n.node_id != target_node_id), None)
        target = next((n for n in replicas if n.node_id == target_node_id), None)
        if source is None or target is None:
            raise RuntimeError(f"Cannot heal shard {shard_id} on {target_node_id}: missing healthy peer or target")

        cname = self._shard_collection_name(collection, shard_id)
        with tempfile.TemporaryDirectory(prefix="bitdb_heal_") as tmp:
            source.client.get_collection(cname).export_snapshot(tmp)
            target.healthy = True
            col = target.client.import_snapshot(cname, tmp)
            return col.stats()

    def cluster_health(self, collection: str) -> Dict[str, Any]:
        shards_info = []
        total_vectors = 0
        for s, replicas in self.placement.items():
            cname = self._shard_collection_name(collection, s)
            healthy_reps = [n for n in replicas if n.healthy]
            count = healthy_reps[0].client.get_collection(cname).count() if healthy_reps else -1
            if count > 0:
                total_vectors += count
            shards_info.append(
                {
                    "shard_id": s,
                    "healthy_replicas": len(healthy_reps),
                    "total_replicas": len(replicas),
                    "active_vectors": count,
                }
            )
        return {
            "collection": collection,
            "num_shards": self.num_shards,
            "replication_factor": self.replication_factor,
            "total_vectors": total_vectors,
            "shards": shards_info,
        }
