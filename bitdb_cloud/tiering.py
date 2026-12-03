"""Object-Storage Tiered Extent & Point-in-Time Snapshot Backup Manager.

BitDB's immutable 128 KB columnar extents and generation manifests map directly
onto object storage (S3 / GCS / MinIO / Local tier) with SHA-256 integrity checks.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from bitdb_sdk import PersistentClient


class ObjectStore(Protocol):
    def put_object(self, key: str, data: bytes) -> None: ...
    def get_object(self, key: str) -> bytes: ...
    def list_prefix(self, prefix: str) -> List[str]: ...
    def exists(self, key: str) -> bool: ...
    def delete_object(self, key: str) -> None: ...


class LocalObjectStore:
    """Filesystem-backed S3-compatible object store for local/NVMe-to-NAS tiering and testing."""

    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        clean = key.lstrip("/")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root)):
            raise ValueError(f"Illegal object key: {key}")
        return target

    def put_object(self, key: str, data: bytes) -> None:
        p = self._resolve(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def get_object(self, key: str) -> bytes:
        p = self._resolve(key)
        if not p.is_file():
            raise FileNotFoundError(f"Object not found: {key}")
        return p.read_bytes()

    def list_prefix(self, prefix: str) -> List[str]:
        base = self._resolve(prefix) if prefix else self.root
        if not base.exists():
            return []
        keys: List[str] = []
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                keys.append(p.relative_to(self.root).as_posix())
        return keys

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete_object(self, key: str) -> None:
        p = self._resolve(key)
        if p.is_file():
            p.unlink()


class S3ObjectStore:
    """AWS S3 / S3-compatible (MinIO, R2, GCS) object store backend (requires optional boto3)."""

    def __init__(self, bucket: str, prefix: str = "", endpoint_url: Optional[str] = None) -> None:
        import boto3

        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self._s3 = boto3.client("s3", endpoint_url=endpoint_url)

    def _k(self, key: str) -> str:
        clean = key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def put_object(self, key: str, data: bytes) -> None:
        self._s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def get_object(self, key: str) -> bytes:
        resp = self._s3.get_object(Bucket=self.bucket, Key=self._k(key))
        return resp["Body"].read()

    def list_prefix(self, prefix: str) -> List[str]:
        full_prefix = self._k(prefix)
        paginator = self._s3.get_paginator("list_objects_v2")
        out: List[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                k = obj["Key"]
                if self.prefix and k.startswith(self.prefix + "/"):
                    k = k[len(self.prefix) + 1 :]
                out.append(k)
        return out

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def delete_object(self, key: str) -> None:
        self._s3.delete_object(Bucket=self.bucket, Key=self._k(key))


class TieredStorageManager:
    """Syncs immutable BitDB collection generations to object storage with SHA-256 PITR manifests."""

    def __init__(self, store: ObjectStore, namespace: str = "bitdb") -> None:
        self.store = store
        self.namespace = namespace.strip("/")

    def _backup_prefix(self, collection: str, snapshot_id: str) -> str:
        return f"{self.namespace}/{collection}/snapshots/{snapshot_id}"

    def push_backup(
        self,
        client: PersistentClient,
        collection: str,
        snapshot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        snap_id = snapshot_id or f"snap_{int(time.time() * 1000)}"
        prefix = self._backup_prefix(collection, snap_id)

        with tempfile.TemporaryDirectory(prefix="bitdb_push_") as tmp:
            tmp_path = Path(tmp)
            col = client.get_collection(collection)
            col.export_snapshot(tmp_path)
            stats = col.stats()

            files_manifest: Dict[str, Dict[str, Any]] = {}
            total_bytes = 0
            for fp in sorted(tmp_path.iterdir()):
                if not fp.is_file():
                    continue
                data = fp.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                obj_key = f"{prefix}/files/{fp.name}"
                self.store.put_object(obj_key, data)
                files_manifest[fp.name] = {"key": obj_key, "size": len(data), "sha256": sha}
                total_bytes += len(data)

            manifest = {
                "snapshot_id": snap_id,
                "collection": collection,
                "created_at_unix": time.time(),
                "generation": stats["generation"],
                "active_vectors": stats["active_vectors"],
                "total_bytes": total_bytes,
                "files": files_manifest,
            }
            self.store.put_object(f"{prefix}/backup_manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))
            return manifest

    def list_backups(self, collection: str) -> List[Dict[str, Any]]:
        prefix = f"{self.namespace}/{collection}/snapshots"
        keys = [k for k in self.store.list_prefix(prefix) if k.endswith("backup_manifest.json")]
        manifests: List[Dict[str, Any]] = []
        for k in keys:
            manifests.append(json.loads(self.store.get_object(k).decode("utf-8")))
        manifests.sort(key=lambda m: m.get("created_at_unix", 0.0))
        return manifests

    def restore_backup(
        self,
        client: PersistentClient,
        source_collection: str,
        snapshot_id: str,
        target_collection: Optional[str] = None,
    ) -> Dict[str, Any]:
        prefix = self._backup_prefix(source_collection, snapshot_id)
        manifest_raw = self.store.get_object(f"{prefix}/backup_manifest.json")
        manifest = json.loads(manifest_raw.decode("utf-8"))

        with tempfile.TemporaryDirectory(prefix="bitdb_restore_") as tmp:
            tmp_path = Path(tmp)
            for fname, info in manifest["files"].items():
                data = self.store.get_object(info["key"])
                actual_sha = hashlib.sha256(data).hexdigest()
                if actual_sha != info["sha256"]:
                    raise ValueError(
                        f"Integrity check failed for {fname}: expected SHA-256 {info['sha256']}, got {actual_sha}"
                    )
                (tmp_path / fname).write_bytes(data)

            dest_name = target_collection or source_collection
            col = client.import_snapshot(dest_name, tmp_path)
            return col.stats()
