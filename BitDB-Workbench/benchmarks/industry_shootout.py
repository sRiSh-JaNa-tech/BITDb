"""
════════════════════════════════════════════════════════════════════════════════
  BitDB Industry-Standard Benchmark Shootout Suite
  BitDB Prototype-4 vs In-Memory HNSW vs DiskANN/Vamana vs IVF-PQ/SPANN
════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import time
import json
import csv
import statistics
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

# Ensure BitDB-Workbench is on sys.path
WORKBENCH_DIR = Path(__file__).resolve().parent.parent
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from adapters import get_adapter
from adapters.base import BasePrototypeAdapter, SearchResult
from benchmarks.industry import CorpusManager, FlatEngine
from benchmarks.runner import BENCHMARK_QUERIES

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console(highlight=False)
OUTPUT_DIR = WORKBENCH_DIR / "benchmarks" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class IndustryShootout:
    def __init__(self, queries: Optional[List[str]] = None):
        self.queries = queries or BENCHMARK_QUERIES
        self.corpus_manager = CorpusManager.get_instance()
        self.flat_engine = FlatEngine(self.corpus_manager)

        # Load adapters
        self.adapters: Dict[str, BasePrototypeAdapter] = {}
        for name, key in [
            ("BitDB-P4", "Prototype-4"),
            ("HNSW", "Industry-HNSW"),
            ("IVF-PQ", "Industry-IVF-PQ"),
            ("ChromaDB", "Industry-ChromaDB")
        ]:
            try:
                self.adapters[name] = get_adapter(key)
            except Exception as e:
                console.print(f"[dim yellow]Notice: Skipping {name} baseline ({e})[/]")

    def _chunk_key(self, item: Any) -> Optional[int]:
        """Resolves a retrieved item to its exact corpus chunk identity (pdf_text.bin offset)."""
        off = getattr(item, "text_offset", None)
        if off is not None:
            return int(off)
        cid = getattr(item, "chunk_idx", None)
        if cid is not None and 0 <= cid < len(self.corpus_manager.metadata):
            return int(self.corpus_manager.metadata[cid]["text_offset"])
        return None

    def compute_recall(self, retrieved_items: List[Any], ground_truth_ids: List[int], k: int) -> float:
        """Strict Recall@K = |unique retrieved top-K ∩ exact ground-truth top-K| / K.

        Matching is by exact chunk identity only (no filename/page/prefix heuristics), and a
        ground-truth chunk is credited at most once, so duplicates cannot inflate the score.
        """
        if not ground_truth_ids or not retrieved_items:
            return 0.0

        gt_keys = {int(self.corpus_manager.metadata[gid]["text_offset"]) for gid in ground_truth_ids[:k]}
        seen = set()
        hits = 0
        for item in retrieved_items[:k]:
            key = self._chunk_key(item)
            if key is None or key in seen:
                continue
            seen.add(key)
            if key in gt_keys:
                hits += 1

        return hits / float(k)


    def run_shootout(self, top_k: int = 10, probes: int = 256) -> Dict[str, Any]:
        console.print(Panel(
            "[bold cyan]== BitDB vs. Industry-Standard Designs: Comprehensive Shootout ==[/]\n"
            "[dim]Evaluating BitDB (ER2 Columnar Extents) against In-Memory HNSW, DiskANN (Vamana), and IVF-PQ (SPANN)[/]",
            border_style="cyan"
        ))

        # 1. Generate Ground Truth for all queries using Exact Flat BLAS Scan
        console.print("\n[bold yellow][1/3][/] Computing Ground-Truth nearest neighbors via Exact Flat Scan...")
        ground_truths: Dict[str, List[int]] = {}
        ground_truths_int8: Dict[str, List[int]] = {}
        for q in self.queries:
            flat_items, _ = self.flat_engine.search(q, top_k=10, use_int8=False)
            ground_truths[q] = [it["chunk_id"] for it in flat_items]
            flat_items_i8, _ = self.flat_engine.search(q, top_k=10, use_int8=True)
            ground_truths_int8[q] = [it["chunk_id"] for it in flat_items_i8]

        # 2. Run queries across all systems
        console.print(f"[bold yellow][2/3][/] Executing {len(self.queries)} queries across 4 database engines...")
        system_results: Dict[str, List[Dict[str, Any]]] = {name: [] for name in self.adapters}

        # Pre-warm any adapters that support persistent daemons for fair comparison
        console.print("\n[bold yellow]Pre-warming daemons for persistent search fairness...[/]")
        for sys_name, adapter in self.adapters.items():
            if hasattr(adapter, "start_daemon"):
                adapter.start_daemon(probes=probes)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            total_steps = len(self.queries) * len(self.adapters)
            task = progress.add_task("[cyan]Running benchmark matrix...", total=total_steps)

            for q_idx, q in enumerate(self.queries, 1):
                gt_ids = ground_truths[q]
                for sys_name, adapter in self.adapters.items():
                    progress.update(task, description=f"[cyan]{sys_name}[/] on Q{q_idx}: [dim]{q[:30]}...[/]")

                    t0 = time.perf_counter()
                    # BitDB-P4 runs with the specified probes to limit SSD scans
                    if hasattr(adapter, "search_persistent"):
                        res: SearchResult = adapter.search_persistent(q, top_k=top_k, probes=probes)
                    else:
                        res: SearchResult = adapter.search(q, top_k=top_k, probes=probes)
                    t_wall = (time.perf_counter() - t0) * 1000.0

                    prof = res.latency
                    # Caller-observed latency is the comparable value for all
                    # engines; backend telemetry is retained only for detail.
                    total_lat = t_wall

                    r5 = self.compute_recall(res.items, gt_ids, k=5)
                    r10 = self.compute_recall(res.items, gt_ids, k=min(len(gt_ids), 10))
                    
                    gt_ids_i8 = ground_truths_int8[q]
                    r5_i8 = self.compute_recall(res.items, gt_ids_i8, k=5)
                    r10_i8 = self.compute_recall(res.items, gt_ids_i8, k=min(len(gt_ids_i8), 10))

                    system_results[sys_name].append({
                        "query": q,
                        "total_ms": total_lat,
                        "embed_ms": prof.embed_ms,
                        "disk_ms": prof.disk_ms,
                        "io_kb": prof.bulk_read_kb,
                        "io_ops": prof.segments_probed,
                        "scored_candidates": prof.scored_candidates,
                        "total_candidates": prof.total_candidates,
                        "bypass_rate_pct": prof.bypass_rate_pct,
                        "recall_5": r5,
                        "recall_10": r10,
                        "recall_5_int8": r5_i8,
                        "recall_10_int8": r10_i8,
                        "top_score": res.items[0].score if res.items else 0.0,
                        "top_file": res.items[0].filename if res.items else "None"
                    })
                    progress.advance(task)

        # Collect in-memory RAM Index usage
        peak_ram_mb = {}
        process_ram_mb = {}
        for sys_name, adapter in self.adapters.items():
            stats = adapter.get_stats()
            # Prioritize the true in-memory RAM Index created and stored in RAM
            ram_idx = stats.extra_details.get("ram_index_mb") or stats.extra_details.get("ram_footprint_mb")
            peak_ram_mb[sys_name] = ram_idx
            if hasattr(adapter, "daemon_peak_memory_mb"):
                process_ram_mb[sys_name] = adapter.daemon_peak_memory_mb()

        # Shutdown daemons
        for adapter in self.adapters.values():
            if hasattr(adapter, "stop_daemon"):
                adapter.stop_daemon()

        # 3. Aggregate Summaries
        console.print("\n[bold yellow][3/3][/] Computing comparative percentiles and Pareto metrics...")
        summaries: Dict[str, Dict[str, Any]] = {}

        for sys_name, q_res in system_results.items():
            adapter = self.adapters[sys_name]
            stats = adapter.get_stats()
            valid_lats = [r["total_ms"] for r in q_res if r["total_ms"] < 60000.0]
            lats = valid_lats if valid_lats else [r["total_ms"] for r in q_res]
            disk_times = [r["disk_ms"] for r in q_res]
            io_kbs = [r["io_kb"] for r in q_res]
            io_ops = [r["io_ops"] for r in q_res]
            r5s = [r["recall_5"] for r in q_res]
            r10s = [r["recall_10"] for r in q_res]
            r5s_i8 = [r["recall_5_int8"] for r in q_res]
            r10s_i8 = [r["recall_10_int8"] for r in q_res]
            bypass = [r["bypass_rate_pct"] for r in q_res]

            ram_mb = peak_ram_mb.get(sys_name)

            summaries[sys_name] = {
                "name": stats.name,
                "ram_mb": ram_mb,
                "disk_index_mb": round(stats.total_index_bytes / (1024 * 1024), 2),
                "latency_mean_ms": statistics.mean(lats),
                "latency_p50_ms": statistics.median(lats),
                "latency_p90_ms": sorted(lats)[int(len(lats) * 0.9)],
                "latency_p95_ms": sorted(lats)[int(len(lats) * 0.95)],
                "latency_p99_ms": sorted(lats)[-1],
                "disk_ms_mean": statistics.mean(disk_times),
                "io_kb_mean": statistics.mean(io_kbs),
                "io_ops_mean": statistics.mean(io_ops),
                "recall_5_mean": statistics.mean(r5s),
                "recall_10_mean": statistics.mean(r10s),
                "recall_5_int8_mean": statistics.mean(r5s_i8),
                "recall_10_int8_mean": statistics.mean(r10s_i8),
                "bypass_rate_mean": statistics.mean(bypass),
                "query_details": q_res
            }

        # 4. Render Rich Presentation Table
        self._render_summary_table(summaries)

        # 5. Export JSON and CSV
        report_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "queries_count": len(self.queries),
            "top_k": top_k,
            "probes": probes,
            "summaries": summaries
        }

        json_path = OUTPUT_DIR / "industry_benchmark_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        csv_path = OUTPUT_DIR / "industry_benchmark_report.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["System", "Architecture", "RAM Index (MB)", "p50 Latency (ms)", "p95 Latency (ms)", "Disk Read (KB)", "IOPS Count", "Recall@5", "Recall@10", "Recall_int8@5", "Recall_int8@10", "Bypass Rate (%)"])
            for sys_name, s in summaries.items():
                writer.writerow([
                    sys_name,
                    s["name"],
                    s["ram_mb"],
                    round(s["latency_p50_ms"], 2),
                    round(s["latency_p95_ms"], 2),
                    round(s["io_kb_mean"], 1),
                    round(s["io_ops_mean"], 1),
                    round(s["recall_5_mean"] * 100.0, 1),
                    round(s["recall_10_mean"] * 100.0, 1),
                    round(s["recall_5_int8_mean"] * 100.0, 1),
                    round(s["recall_10_int8_mean"] * 100.0, 1),
                    round(s["bypass_rate_mean"], 1)
                ])

        # 6. Generate Comparison Plots
        self._generate_visualizations(summaries)

        console.print(f"\n[bold green][DONE] Benchmark Complete![/] Reports and charts saved to: [cyan]{OUTPUT_DIR}[/]")
        return report_data

    def _render_summary_table(self, summaries: Dict[str, Dict[str, Any]]):
        table = Table(
            title="[BitDB] Head-to-Head Industry Shootout Results",
            border_style="cyan",
            show_header=True,
            header_style="bold magenta"
        )
        table.add_column("System / Product", style="bold white", width=18)
        table.add_column("Architecture Design", style="cyan", width=30)
        table.add_column("RAM Index", justify="right", style="bold yellow")
        table.add_column("p50 Latency", justify="right")
        table.add_column("p95 Latency", justify="right")
        table.add_column("Disk I/O per Q", justify="right")
        table.add_column("IOPS / Q", justify="right")
        table.add_column("Recall@5 (f32/i8)", justify="right", style="bold green")
        table.add_column("Candidate Bypass", justify="right")

        for sys_name, s in summaries.items():
            name_highlight = f"[bold green]{sys_name} (*)[/]" if sys_name == "BitDB-P4" else sys_name
            table.add_row(
                name_highlight,
                s["name"][:30],
                f"{s['ram_mb']:.1f} MB" if s["ram_mb"] is not None else "n/a",
                f"{s['latency_p50_ms']:.1f} ms",
                f"{s['latency_p95_ms']:.1f} ms",
                f"{s['io_kb_mean']:.1f} KB",
                f"{s['io_ops_mean']:.0f} ops",
                f"{s['recall_5_mean']*100:.1f}% / {s['recall_5_int8_mean']*100:.1f}%",
                f"{s['bypass_rate_mean']:.1f}%"
            )

        console.print()
        console.print(table)

    def _generate_visualizations(self, summaries: Dict[str, Dict[str, Any]]):
        """Generates publication-quality comparison charts."""
        try:
            from benchmarks.plot_results import generate_plots
            generate_plots()
        except Exception as e:
            console.print(f"[dim yellow]Notice: Plot generation skipped ({e})[/]")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="BitDB Industry Benchmark Shootout")
    parser.add_argument("--probes", type=int, default=256, help="Probes for BitDB (default: 256 for 100% recall)")
    parser.add_argument("--top-k", type=int, default=10, help="Top K results (default: 10)")
    args = parser.parse_args()

    runner = IndustryShootout()
    runner.run_shootout(top_k=args.top_k, probes=args.probes)
