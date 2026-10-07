"""
Adapter for Prototype-4:
Elastic Radix Extent Routing (ER2) Columnar Storage Engine
Features: Multi-Index Hashing (MIH), 128 KB Columnar Extents, WAND Centroid/Radius Pruning, AVX2 Harley-Seal Popcount, and ADC 2-Stage I/O.
"""

import re
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from .base import BasePrototypeAdapter, SearchResult, SearchItem, LatencyProfile, IndexStats

class Prototype4Adapter(BasePrototypeAdapter):
    def __init__(self, key: str, info: Dict[str, Any]):
        super().__init__(key, info)
        self.build_dir = self.root_path / "build"
        self.search_bin = self.build_dir / info["search_bin"]
        self.build_bin = self.build_dir / info["build_bin"]
        self.storage_dir = self.root_path / info["storage_dir"]

    def get_stats(self) -> IndexStats:
        has_binaries = self.search_bin.exists() and self.build_bin.exists()
        chunk_store = self.storage_dir / "chunk_store.bin"
        seg_dir = self.storage_dir / "segment_dir.bin"
        mih_table = self.storage_dir / "mih_table.bin"
        doc_catalog = self.storage_dir / "doc_catalog.bin"

        is_built = has_binaries and chunk_store.exists() and seg_dir.exists() and mih_table.exists()

        total_bytes = 0
        chunk_store_bytes = 0
        doc_count = 0
        chunk_count = 0
        extra_details = {
            "extent_size_kb": 128,
            "extent_count": 0,
            "mih_table_size_bytes": 0,
            "segments_count": 256,
            "simd_vectorization": "AVX2 Harley-Seal (_mm256_shuffle_epi8)",
            "pruning_model": "Geometric WAND (Cauchy-Schwarz Upper Bound)",
            "io_model": "2-Stage ADC Crossover (Scatter vs Contiguous)"
        }

        if self.storage_dir.exists():
            for p in self.storage_dir.glob("*.bin"):
                size = p.stat().st_size
                total_bytes += size
                if p.name == "chunk_store.bin":
                    chunk_store_bytes = size
                    extra_details["extent_count"] = size // 131072
                elif p.name == "mih_table.bin":
                    extra_details["mih_table_size_bytes"] = size

        if doc_catalog.exists():
            # In doc_catalog.bin: 8-byte header (num_docs, active_docs) + entries
            try:
                with open(doc_catalog, "rb") as f:
                    data = f.read(8)
                    if len(data) >= 8:
                        import struct
                        num_docs, active_docs = struct.unpack("<II", data[:8])
                        doc_count = active_docs if active_docs > 0 else num_docs
            except Exception:
                pass

        if seg_dir.exists():
            try:
                # SegDirHeader: magic(4), version(4), num_segments(4), reserved(4) = 16 bytes
                # SegEntry: chunk_store_offset(8), chunk_count(4), ext_chain_head(4), centroid(384*4=1536), max_radius(4) = 1556 bytes
                with open(seg_dir, "rb") as f:
                    hdr = f.read(16)
                    import struct
                    total_chunks = 0
                    entry_sz = 1556
                    while True:
                        buf = f.read(entry_sz)
                        if len(buf) < entry_sz:
                            break
                        _, cnt, _, _, _ = struct.unpack("<QII1536s4s", buf[:1556])
                        total_chunks += cnt
                    chunk_count = total_chunks
            except Exception:
                pass

        ram_index_files = ["segment_dir.bin", "segment_extents.bin", "mih_table.bin", "doc_catalog.bin"]
        ram_index_bytes = 0
        if self.storage_dir.exists():
            for fn in ram_index_files:
                fp = self.storage_dir / fn
                if fp.exists():
                    ram_index_bytes += fp.stat().st_size
        extra_details["ram_index_mb"] = round(ram_index_bytes / (1024 * 1024), 2)
        extra_details["ram_footprint_mb"] = extra_details["ram_index_mb"]

        return IndexStats(
            key=self.key,
            name=self.info["name"],
            description=self.info["description"],
            is_built=is_built,
            has_binaries=has_binaries,
            total_index_bytes=total_bytes,
            chunk_store_bytes=chunk_store_bytes,
            doc_count=doc_count,
            chunk_count=chunk_count,
            extra_details=extra_details
        )

    def search(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        if not self.search_bin.exists():
            return SearchResult(
                query=query,
                top_k=top_k,
                probes=probes,
                exit_code=-1,
                error_message=f"Search binary not found at {self.search_bin}"
            )

        cmd = [str(self.search_bin), query, str(top_k), str(probes)]
        try:
            res = subprocess.run(
                cmd,
                cwd=str(self.root_path),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120
            )
            raw_stdout = res.stdout
            items = self._parse_items(raw_stdout)
            latency = self._parse_latency(raw_stdout)
            return SearchResult(
                query=query,
                top_k=top_k,
                probes=probes,
                items=items,
                latency=latency,
                raw_stdout=raw_stdout,
                exit_code=res.returncode
            )
        except Exception as e:
            return SearchResult(
                query=query,
                top_k=top_k,
                probes=probes,
                exit_code=-1,
                error_message=str(e)
            )

    # ── Persistent warm daemon (fair-latency mode) ─────────────────────────
    _SENTINEL = "[BITDB_QUERY_DONE]"

    def start_daemon(self, probes: int = 4, timeout: float = 180.0) -> float:
        """Launches BitDBSearch in interactive mode and waits until the model is warm.
        Returns the one-time startup cost in ms (process launch + Python init + model warm-up)."""
        import threading, time
        self.stop_daemon()
        self._daemon_probes = probes
        self._buf = bytearray()
        self._cv = threading.Condition()
        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            [str(self.search_bin), "--interactive", "--json", "--probes", str(probes)],
            cwd=str(self.root_path),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

        def _reader():
            while True:
                chunk = self._proc.stdout.read1(65536)
                if not chunk:
                    break
                with self._cv:
                    self._buf.extend(chunk)
                    self._cv.notify_all()

        self._reader = threading.Thread(target=_reader, daemon=True)
        self._reader.start()
        self._read_until(b"bitdb> ", timeout)
        return (time.perf_counter() - t0) * 1000.0

    def _read_until(self, marker: bytes, timeout: float) -> bytes:
        import time
        deadline = time.perf_counter() + timeout
        with self._cv:
            while True:
                idx = self._buf.find(marker)
                if idx >= 0:
                    data = bytes(self._buf[:idx + len(marker)])
                    del self._buf[:idx + len(marker)]
                    return data
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or self._proc.poll() is not None:
                    raise TimeoutError("BitDB daemon did not respond")
                self._cv.wait(timeout=min(remaining, 0.5))

    def search_persistent(self, query: str, top_k: int = 5, probes: int = 4) -> SearchResult:
        """Runs a query against the already-warm daemon (no process startup, no model load)."""
        if getattr(self, "_proc", None) is None or self._proc.poll() is not None \
                or getattr(self, "_daemon_probes", None) != probes:
            self.start_daemon(probes)
        try:
            line = f"{query} --K {top_k}\n"
            self._proc.stdin.write(line.encode("utf-8"))
            self._proc.stdin.flush()
            raw = self._read_until((self._SENTINEL + "\r\n").encode(), 120.0) if False else \
                self._read_until(self._SENTINEL.encode(), 120.0)
            raw_stdout = raw.decode("utf-8", errors="replace")
            
            # Try parsing as JSON first
            import json
            items = []
            prof = LatencyProfile()
            try:
                start_json = raw_stdout.find('{')
                end_json = raw_stdout.rfind('}') + 1
                if start_json >= 0 and end_json > start_json:
                    data = json.loads(raw_stdout[start_json:end_json])
                    for r in data.get("results", []):
                        items.append(SearchItem(
                            rank=r.get("rank", 0),
                            score=float(r.get("score", 0.0)),
                            filename=r.get("filename", "Unknown"),
                            page=r.get("page_num", 0),
                            passage=r.get("passage", ""),
                            doc_id=r.get("doc_id"),
                            chunk_idx=None,
                            text_offset=r.get("text_offset")
                        ))
                    lat = data.get("latency_ms", {})
                    prof.total_ms = float(lat.get("total", 0.0))
                    prof.embed_ms = float(lat.get("embed", 0.0))
                    prof.disk_ms = float(lat.get("disk", 0.0))
                    prof.passage_ms = float(lat.get("text", 0.0))
                    
                    stats = data.get("stats", {})
                    prof.scored_candidates = int(stats.get("scored", 0))
                    prof.total_candidates = int(stats.get("candidates", 0))
                    if prof.total_candidates > 0:
                        prof.bypass_rate_pct = round(100.0 * (1.0 - prof.scored_candidates / prof.total_candidates), 2)
                    prof.bulk_read_kb = float(stats.get("io_kb", 0.0))
                    prof.segments_probed = probes
            except Exception:
                # Fallback to regex if JSON parsing fails
                items = self._parse_items(raw_stdout)
                prof = self._parse_latency(raw_stdout)
                
            return SearchResult(
                query=query, top_k=top_k, probes=probes,
                items=items,
                latency=prof,
                raw_stdout=raw_stdout, exit_code=0,
            )
        except Exception as e:
            return SearchResult(query=query, top_k=top_k, probes=probes, exit_code=-1, error_message=str(e))

    def daemon_peak_memory_mb(self) -> float:
        """Peak working set (MB) of the whole BitDBSearch process (C++ + embedded Python + model)."""
        import psutil
        if getattr(self, "_proc", None) is None:
            return 0.0
        mi = psutil.Process(self._proc.pid).memory_info()
        return getattr(mi, "peak_wset", mi.rss) / (1024 * 1024)

    def stop_daemon(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(b"exit\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
        self._proc = None

    def _parse_items(self, output: str) -> list:
        items = []
        # Matches blocks with Unicode (┌─ / │ / └) or ASCII (+-- / | / +--)
        rank_blocks = re.split(r"(?:┌─|\+--)\s*Rank\s+(\d+)", output)
        for i in range(1, len(rank_blocks), 2):
            rank = int(rank_blocks[i])
            block = rank_blocks[i+1]

            score_match = re.search(r"Score\s*:\s*([\d\.\-]+)", block)
            score = float(score_match.group(1)) if score_match else 0.0

            file_match = re.search(r"File\s*:\s*(.+)", block)
            filename = file_match.group(1).strip() if file_match else "Unknown"

            page_match = re.search(r"Page\s*:\s*(\d+)", block)
            page = int(page_match.group(1)) if page_match else 0

            passage_match = re.search(r'Passage\s*:\s*["\']?(.*?)(?:["\']?\s*(?:\n\s*[+\└│|]|\Z))', block, re.DOTALL)
            passage = passage_match.group(1).strip().rstrip('"\'') if passage_match else ""

            doc_id_match = re.search(r"Doc ID\s*:\s*(\d+)", block)
            doc_id = int(doc_id_match.group(1)) if doc_id_match else None

            chunk_idx = None  # BitDB has no corpus-global integer ID; identity is text_offset
            offset_match = re.search(r"Offset\s*:\s*(\d+)", block)
            text_offset = int(offset_match.group(1)) if offset_match else None

            items.append(SearchItem(
                rank=rank,
                score=score,
                filename=filename,
                page=page,
                passage=passage,
                doc_id=doc_id,
                chunk_idx=chunk_idx,
                text_offset=text_offset
            ))
        return items

    def _parse_latency(self, output: str) -> LatencyProfile:
        prof = LatencyProfile()
        m_embed = re.search(r"Query Embedding\s*:\s*([\d\.]+)\s*ms", output)
        if m_embed:
            prof.embed_ms = float(m_embed.group(1))

        m_disk = re.search(r"SSD Extent Scan\s*:\s*([\d\.]+)\s*ms", output)
        if m_disk:
            prof.disk_ms = float(m_disk.group(1))

        # Check records scored vs candidates
        m_scored = re.search(r"(?:Records Scored|scored)\s*:\s*(\d+)\s*/\s*(\d+)\s*candidates", output)
        if not m_scored:
            m_scored = re.search(r"SSD Extent Scan\s*:\s*[\d\.]+\s*ms\s*\(\s*(\d+)\s*scored\s*/\s*(\d+)\s*candidates\)", output)
        if m_scored:
            prof.scored_candidates = int(m_scored.group(1))
            prof.total_candidates = int(m_scored.group(2))
            if prof.total_candidates > 0:
                prof.bypass_rate_pct = round(100.0 * (1.0 - prof.scored_candidates / prof.total_candidates), 2)

        # Bulk I/O read
        m_io = re.search(r"Bulk I/O Read\s*:\s*([\d\.]+)\s*KB", output)
        if m_io:
            prof.bulk_read_kb = float(m_io.group(1))

        # Segments probed
        m_seg = re.search(r"Segments Probed\s*:\s*(\d+)", output)
        if not m_seg:
            m_seg = re.search(r"Bulk I/O Read\s*:\s*[\d\.]+\s*KB\s*in\s*(\d+)\s*segments", output)
        if not m_seg:
            m_seg = re.search(r"Probing\s+(\d+)\s+segment", output)
        if m_seg:
            prof.segments_probed = int(m_seg.group(1))

        m_pass = re.search(r"Passage Fetch\s*:\s*([\d\.]+)\s*ms", output)
        if m_pass:
            prof.passage_ms = float(m_pass.group(1))

        m_tot = re.search(r"Total Latency\s*:\s*([\d\.]+)\s*ms", output)
        if m_tot:
            prof.total_ms = float(m_tot.group(1))

        return prof

    def rebuild_index(self) -> bool:
        if not self.build_bin.exists():
            return False
        cmd = [str(self.build_bin), "--rebuild"]
        try:
            res = subprocess.run(cmd, cwd=str(self.root_path), timeout=600)
            return res.returncode == 0
        except Exception:
            return False

    def get_catalog_output(self) -> str:
        """Runs print_catalog.exe to display indexed document status."""
        cat_bin = self.build_dir / "print_catalog.exe"
        if not cat_bin.exists():
            return "print_catalog.exe not found in build directory."
        try:
            res = subprocess.run([str(cat_bin)], cwd=str(self.root_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            return res.stdout
        except Exception as e:
            return f"Error executing print_catalog: {e}"

    def get_segment_dir_output(self) -> str:
        """Runs print_segment_dir.exe to display segment distribution."""
        seg_bin = self.build_dir / "print_segment_dir.exe"
        if not seg_bin.exists():
            return "print_segment_dir.exe not found in build directory."
        try:
            res = subprocess.run([str(seg_bin)], cwd=str(self.root_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            return res.stdout
        except Exception as e:
            return f"Error executing print_segment_dir: {e}"

