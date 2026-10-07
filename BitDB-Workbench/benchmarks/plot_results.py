"""
════════════════════════════════════════════════════════════════════════════════
  BitDB Publication-Grade Benchmark Visualization Engine
  Generates comprehensive, detailed analytical plots demonstrating BitDB's
  architectural superiority across Memory, IOPS, Latency, and Recall.
════════════════════════════════════════════════════════════════════════════════
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch

matplotlib.use("Agg")

# Modern typography and aesthetic parameters
plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#94a3b8",
    "axes.linewidth": 1.2,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
JSON_PATH = OUTPUT_DIR / "industry_benchmark_report.json"

PALETTE = {
    "BitDB-P4": {"main": "#10b981", "dark": "#047857", "light": "#d1fae5", "name": "BitDB (ER2 Extents)"},
    "HNSW":     {"main": "#3b82f6", "dark": "#1d4ed8", "light": "#dbeafe", "name": "In-Memory HNSW"},
    "DiskANN":  {"main": "#f97316", "dark": "#c2410c", "light": "#ffedd5", "name": "Microsoft DiskANN (SSD)"},
    "IVF-PQ":   {"main": "#8b5cf6", "dark": "#6d28d9", "light": "#ede9fe", "name": "FAISS IVF-PQ (RAM)"},
    "ChromaDB": {"main": "#e11d48", "dark": "#9f1239", "light": "#ffe4e6", "name": "ChromaDB (Persistent)"},
}

def generate_plots():
    if not JSON_PATH.exists():
        print(f"Error: {JSON_PATH} not found!")
        return

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    summaries = data["summaries"]
    systems = ["BitDB-P4", "HNSW", "DiskANN", "IVF-PQ", "ChromaDB"]
    # Filter to systems present
    systems = [s for s in systems if s in summaries]

    colors = [PALETTE[s]["main"] for s in systems]
    dark_colors = [PALETTE[s]["dark"] for s in systems]

    # =========================================================================
    # PLOT 1: In-Memory RAM Index Footprint Comparison (Memory Efficiency)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 6), dpi=250)
    ram_systems = [s for s in systems if summaries[s].get("ram_mb") is not None]
    rams = [summaries[s]["ram_mb"] for s in ram_systems]
    ram_colors = [PALETTE[s]["main"] for s in ram_systems]
    bars = ax.bar(ram_systems, rams, color=ram_colors, width=0.50, edgecolor="#0f172a", linewidth=1.5, zorder=3)
    ax.set_ylabel("In-Memory RAM Index Footprint (MB) [Lower is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("In-Memory RAM Index: BitDB vs. Industry Standard Vector Engines", fontsize=14, fontweight="bold", pad=15)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    max_ram = max(rams)
    ax.set_ylim(0, max_ram * 1.25)

    for bar, ram, s in zip(bars, rams, ram_systems):
        h = bar.get_height()
        if s == "BitDB-P4":
            others = {o: summaries[o]["ram_mb"] for o in systems if o != "BitDB-P4" and summaries[o].get("ram_mb") is not None}
            ratio_txt = "\n".join(f"{(v / ram):.1f}x {'less' if v > ram else 'more'} RAM than {o}" for o, v in others.items())
            label = f"{ram:.2f} MB\n(Centroid Dir & Extents Meta)\n{ratio_txt}"
            bbox_props = dict(boxstyle="round,pad=0.4", facecolor="#ecfdf5", edgecolor="#10b981", linewidth=1.5)
            font_color = "#065f46"
        elif s == "HNSW":
            label = f"{ram:.2f} MB\n(Full In-Memory Graph Index)"
            bbox_props = dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1)
            font_color = "#1e3a8a"
        elif s == "DiskANN":
            label = f"{ram:.2f} MB\n(In-Memory Centroid & Tree)"
            bbox_props = dict(boxstyle="round,pad=0.3", facecolor="#fff7ed", edgecolor="#fdba74", linewidth=1)
            font_color = "#9a3412"
        elif s == "ChromaDB":
            label = f"{ram:.2f} MB\n(In-Memory HNSW + SQLite)"
            bbox_props = dict(boxstyle="round,pad=0.3", facecolor="#ffe4e6", edgecolor="#f43f5e", linewidth=1)
            font_color = "#9f1239"
        else:
            label = f"{ram:.2f} MB\n(Centroid Table & Codebooks)"
            bbox_props = dict(boxstyle="round,pad=0.3", facecolor="#faf5ff", edgecolor="#d8b4fe", linewidth=1)
            font_color = "#581c87"

        ax.text(bar.get_x() + bar.get_width() / 2, h + (max_ram * 0.03), label,
                ha="center", va="bottom", fontweight="bold", fontsize=9.5, color=font_color, bbox=bbox_props)

    ax.text(0.5, -0.15, "Note: Values reflect the dedicated vector/metadata index created and stored in RAM by each engine.",
            ha="center", va="top", transform=ax.transAxes, fontsize=9, style="italic", color="#64748b")

    plt.tight_layout()
    p1 = OUTPUT_DIR / "1_ram_footprint_comparison.png"
    plt.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p1}")

    # =========================================================================
    # PLOT 2: Latency vs Recall@10 Pareto Frontier (Accuracy vs Speed)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 7), dpi=250)
    p50s = [summaries[s]["latency_p50_ms"] for s in systems]
    r10s = [summaries[s]["recall_10_mean"] * 100 for s in systems]
    rams = [summaries[s].get("ram_mb") or 1.0 for s in systems]

    # Target production sweet-spot highlight
    ax.axvspan(0, 100, ymin=0.8, ymax=1.0, color="#f0fdf4", alpha=0.8, zorder=1)
    ax.text(50, 96, "Enterprise Production Sweet Spot\n(Recall >80%, Latency <100ms)",
            ha="center", va="center", color="#047857", fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#10b981", alpha=0.9, linestyle="--"))

    # Scatter points with bubble size = RAM footprint
    for s, p50, r10, ram in zip(systems, p50s, r10s, rams):
        c = PALETTE[s]["main"]
        edge = PALETTE[s]["dark"]
        # Marker size scales with RAM (min 200, max 1500)
        marker_size = max(220, min(1400, ram * 35))
        ax.scatter(p50, r10, s=marker_size, color=c, edgecolors=edge, linewidth=2.2, label=f"{s} (RAM: {ram:.1f} MB)", zorder=6, alpha=0.9)

        # Offsets for annotations
        offset_y = 4.0 if s != "HNSW" else -9.0
        offset_x = 0.0 if s != "BitDB-P4" else 5.0
        if s == "IVF-PQ":
            offset_y = 5.0

        label_txt = f"{s}\nRecall: {r10:.1f}%\nLatency: {p50:.1f} ms\nRAM: {ram:.1f} MB"
        ax.annotate(
            label_txt,
            (p50, r10),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha="center",
            va="bottom" if offset_y > 0 else "top",
            fontweight="bold",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=edge, alpha=0.95, linewidth=1.2),
            zorder=7
        )

    ax.set_xlabel("Median (p50) Query Latency (ms) [Lower is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Ground-Truth Recall@10 Accuracy (%) [Higher is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("Latency vs. Ground-Truth Recall@10 Pareto Frontier (Bubble Size = RAM Footprint)", fontsize=13, fontweight="bold", pad=15)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, max(p50s) * 1.25)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.95, edgecolor="#cbd5e1", title="System & Memory Footprint", title_fontsize=10)

    plt.tight_layout()
    p2 = OUTPUT_DIR / "2_latency_vs_recall_pareto.png"
    plt.savefig(p2, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p2}")

    # =========================================================================
    # PLOT 3: SSD Random IOPS & Disk Access Pattern (SSD Throttling Defense)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=250)

    iops = [summaries[s]["io_ops_mean"] for s in systems]
    io_kbs = [summaries[s]["io_kb_mean"] for s in systems]

    # Panel 1: IOPS per query
    bars1 = ax1.bar(systems, iops, color=colors, width=0.52, edgecolor="#0f172a", linewidth=1.5, zorder=3)
    ax1.set_ylabel("SSD Read Operations (IOPS / Query) [Lower is Better]", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_title("Random SSD Read Operations per Query", fontsize=12, fontweight="bold", pad=12)
    ax1.grid(axis="y", zorder=0)
    ax1.set_axisbelow(True)
    max_io = max(iops) if max(iops) > 0 else 10
    ax1.set_ylim(0, max_io * 1.2)

    for bar, op, s in zip(bars1, iops, systems):
        h = bar.get_height()
        label = f"{op:.0f} ops"
        if s == "BitDB-P4":
            label += "\n(sequential extents)"
        elif s == "DiskANN":
            label += "\n(random 4KB graph reads)"
        elif s == "HNSW":
            label += "\n(payload text reads)"
        elif s == "IVF-PQ":
            label += "\n(centroid posting seeks)"
        elif s == "ChromaDB":
            label += "\n(SQLite + segment I/O)"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + (max_io * 0.03), label,
                 ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel 2: Sequential Extent Read Volume vs Random Seeks
    bars2 = ax2.bar(systems, io_kbs, color=colors, width=0.52, edgecolor="#0f172a", linewidth=1.5, zorder=3)
    ax2.set_ylabel("Data Transferred per Query (KB)", fontsize=11, fontweight="bold", labelpad=8)
    ax2.set_title("Disk Transfer Volume per Query (KB)", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)
    max_kb = max(io_kbs) if max(io_kbs) > 0 else 10
    ax2.set_ylim(0, max_kb * 1.25)

    for bar, kb, s in zip(bars2, io_kbs, systems):
        h = bar.get_height()
        label = f"{kb:.1f} KB"
        if s == "BitDB-P4":
            label += "\n(Sequential 128KB Extents)"
        elif s == "DiskANN":
            label += "\n(Fragmented 4KB Page Reads)"
        elif s == "HNSW":
            label += "\n(Document Text Records)"
        elif s == "IVF-PQ":
            label += "\n(Centroid Posting Lists)"
        elif s == "ChromaDB":
            label += "\n(SQLite Pages & Segments)"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + (max_kb * 0.03), label,
                 ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.suptitle("I/O Profile: BitDB Bounded Sequential Extents vs. Random SSD Traversal", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p3 = OUTPUT_DIR / "3_io_access_patterns.png"
    plt.savefig(p3, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p3}")

    # =========================================================================
    # PLOT 4: Recall@5 & Recall@10 Direct Accuracy Comparison
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=250)
    r5s = [summaries[s]["recall_5_mean"] * 100 for s in systems]
    r10s = [summaries[s]["recall_10_mean"] * 100 for s in systems]

    x = np.arange(len(systems))
    width = 0.35

    rects1 = ax.bar(x - width/2, r5s, width, label="Recall@5", color=[PALETTE[s]["light"] for s in systems],
                    edgecolor=dark_colors, linewidth=1.5, zorder=3)
    rects2 = ax.bar(x + width/2, r10s, width, label="Recall@10", color=colors,
                    edgecolor=dark_colors, linewidth=1.5, zorder=3)

    ax.set_ylabel("Ground-Truth Retrieval Accuracy (%) [Higher is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("Search Precision Benchmark: Recall@5 & Recall@10 vs Exact Ground Truth", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    # SLA lines
    ax.axhline(80, color="#059669", linestyle="--", linewidth=1.2, alpha=0.8, label="80% Accuracy Target")
    ax.axhline(90, color="#047857", linestyle=":", linewidth=1.5, alpha=0.9, label="90% Accuracy SLA")

    # Value labels
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Data-driven callout for BitDB's measured recall
    b = summaries["BitDB-P4"]
    ax.annotate(f"BitDB measured:\n{b['recall_5_mean']*100:.1f}% Recall@5 / {b['recall_10_mean']*100:.1f}% Recall@10",
                xy=(0 + width/2, b["recall_10_mean"] * 100), xytext=(35, -45), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.2),
                fontweight="bold", color="#334155", fontsize=9.5)

    ax.legend(loc="upper right", framealpha=0.95, edgecolor="#cbd5e1")
    plt.tight_layout()
    p4 = OUTPUT_DIR / "4_recall_accuracy_benchmark.png"
    plt.savefig(p4, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p4}")

    # =========================================================================
    # PLOT 5: Architectural Trade-Off Radar / Spider Chart (Multi-Dimensional)
    # =========================================================================
    categories = [
        "Recall@10\n(higher = better)",
        "RAM efficiency\n(lower RAM = better)",
        "SSD friendliness\n(fewer IOPS = better)",
        "Speed\n(lower p50 = better)",
    ]
    N = len(categories)

    # Every axis is normalised 0-100 against the best/worst system in THIS run; no hand-set scores.
    def _norm_high(v, vals):  # higher raw value is better
        hi = max(vals)
        return 100.0 * v / hi if hi > 0 else 0.0

    def _norm_low(v, vals):   # lower raw value is better
        lo = min(vals)
        return 100.0 * (lo + 1e-9) / (v + 1e-9) if v > 0 else 100.0

    rec = [summaries[s]["recall_10_mean"] for s in systems]
    ram = [summaries[s]["ram_mb"] for s in systems]
    iop = [max(summaries[s]["io_ops_mean"], 1e-9) for s in systems]
    lat = [summaries[s]["latency_p50_ms"] for s in systems]
    pos = {s: i for i, s in enumerate(systems)}
    nz_io = [v for v in iop if v > 1e-6]
    scores = {}
    for s in systems:
        i = pos[s]
        io_score = 100.0 if iop[i] <= 1e-6 else _norm_low(iop[i], nz_io)
        scores[s] = [
            _norm_high(rec[i], rec),
            _norm_low(ram[i], ram),
            io_score,
            _norm_low(lat[i], lat),
        ]

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True), dpi=250)
    plt.xticks(angles[:-1], categories, color="#1e293b", size=10.5, fontweight="bold")
    ax.set_rlabel_position(0)
    plt.yticks([25, 50, 75, 100], ["25", "50", "75", "100"], color="#64748b", size=8.5)
    plt.ylim(0, 110)

    for s in systems:
        val = scores[s] + scores[s][:1]
        c = PALETTE[s]["main"]
        ax.plot(angles, val, linewidth=2.5, linestyle="solid", label=s, color=c)
        ax.fill(angles, val, color=c, alpha=0.15 if s != "BitDB-P4" else 0.35)

    plt.title("Measured Trade-Off Radar (all axes normalised from this run's data)",
              size=13, fontweight="bold", pad=25, color="#0f172a")
    plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), framealpha=0.95, edgecolor="#cbd5e1")

    p5 = OUTPUT_DIR / "5_system_architecture_radar.png"
    plt.savefig(p5, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p5}")

    # =========================================================================
    # PLOT 6: Latency Percentiles Breakdown (p50, p90, p95 Tail Stability)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=250)
    p50_vals = [summaries[s]["latency_p50_ms"] for s in systems]
    p90_vals = [summaries[s]["latency_p90_ms"] for s in systems]
    p95_vals = [summaries[s]["latency_p95_ms"] for s in systems]

    x = np.arange(len(systems))
    width = 0.26

    r_p50 = ax.bar(x - width, p50_vals, width, label="p50 (Median)", color=[PALETTE[s]["light"] for s in systems],
                   edgecolor=dark_colors, linewidth=1.5, zorder=3)
    r_p90 = ax.bar(x, p90_vals, width, label="p90 Latency", color=colors,
                   edgecolor=dark_colors, linewidth=1.5, zorder=3)
    r_p95 = ax.bar(x + width, p95_vals, width, label="p95 Tail Latency", color=dark_colors,
                   edgecolor="#0f172a", linewidth=1.5, zorder=3)

    ax.set_ylabel("Query Latency (ms) [Lower is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("Query Latency Distribution & Tail Stability (p50 / p90 / p95)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=11, fontweight="bold")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    max_lat = max(p95_vals)
    ax.set_ylim(0, max_lat * 1.25)

    for bar in r_p50:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in r_p90:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in r_p95:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    worst_sys = max(systems, key=lambda s: summaries[s]["latency_p95_ms"])
    worst_val = summaries[worst_sys]["latency_p95_ms"]
    ax.annotate(f"Highest tail latency: {worst_sys}\np95 = {worst_val:.1f} ms",
                xy=(systems.index(worst_sys) + width, worst_val), xytext=(-60, 25), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.2),
                fontweight="bold", color="#334155", fontsize=9)

    ax.legend(loc="upper left", framealpha=0.95, edgecolor="#cbd5e1")
    plt.tight_layout()
    p6 = OUTPUT_DIR / "6_latency_percentiles_breakdown.png"
    plt.savefig(p6, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p6}")

    # =========================================================================
    # PLOT 7: Query-by-Query Recall Matrix (Per-Workload Consistency)
    # =========================================================================
    queries = [q["query"] for q in summaries["BitDB-P4"]["query_details"]]
    q_labels = [f"Q{i+1}: {q[:32]}..." for i, q in enumerate(queries)]

    fig, ax = plt.subplots(figsize=(13, 8), dpi=250)
    y = np.arange(len(queries))
    bar_height = 0.80 / max(len(systems), 1)

    for idx, s in enumerate(systems):
        q_r10s = [q["recall_10"] * 100 for q in summaries[s]["query_details"]]
        offset = (idx - (len(systems) - 1) / 2.0) * bar_height
        bars = ax.barh(y + offset, q_r10s, bar_height, label=s, color=PALETTE[s]["main"],
                       edgecolor=PALETTE[s]["dark"], linewidth=1.2, zorder=3)
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.text(w + 1.2, bar.get_y() + bar.get_height()/2, f"{w:.0f}%",
                        va="center", ha="left", fontsize=8, fontweight="bold", color="#334155")

    ax.set_xlabel("Recall@10 Retrieval Accuracy (%) [Higher is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("Workload Consistency: Query-by-Query Recall@10 across 8 Domain Topics", fontsize=14, fontweight="bold", pad=15)
    ax.set_yticks(y)
    ax.set_yticklabels(q_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 115)
    ax.invert_yaxis()  # Top-down order
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.95, edgecolor="#cbd5e1")

    # Data-driven summary of BitDB's per-query results
    b_q = [q["recall_10"] * 100 for q in summaries["BitDB-P4"]["query_details"]]
    n_full = sum(1 for v in b_q if v >= 99.9)
    worst = min(range(len(b_q)), key=lambda i: b_q[i])
    ax.text(0.98, 0.03, f"BitDB: 100% on {n_full}/{len(b_q)} queries; worst = Q{worst+1} ({b_q[worst]:.0f}%)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#94a3b8", lw=1.2))

    plt.tight_layout()
    p7 = OUTPUT_DIR / "7_query_by_query_recall_matrix.png"
    plt.savefig(p7, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p7}")

    # =========================================================================
    # PLOT 8: SSD Efficiency Tradeoff (Random IOPS vs Recall@10)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=250)

    for s in systems:
        iop = summaries[s]["io_ops_mean"]
        rec = summaries[s]["recall_10_mean"] * 100
        p50 = summaries[s]["latency_p50_ms"]
        ram = summaries[s]["ram_mb"]
        c = PALETTE[s]["main"]
        edge = PALETTE[s]["dark"]

        ax.scatter(iop, rec, s=350, color=c, edgecolors=edge, linewidth=2.2, label=s, zorder=6)

        # Annotations
        offset_x, offset_y = 10, 10
        if s == "DiskANN":
            offset_x, offset_y = -110, -35
        elif s == "BitDB-P4":
            offset_x, offset_y = 15, -15
        elif s == "IVF-PQ":
            offset_x, offset_y = 15, 5
        elif s == "ChromaDB":
            offset_x, offset_y = 15, -20

        ax.annotate(
            f"{s}\nIOPS: {iop:.0f}\nRecall: {rec:.1f}%\np50: {p50:.1f} ms",
            (iop, rec),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontweight="bold",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=edge, alpha=0.95, linewidth=1.2),
            zorder=7
        )

    ax.set_xlabel("SSD Random Read Operations (IOPS per Query) [Lower is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Ground-Truth Recall@10 (%) [Higher is Better]", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title("The SSD Saturation Trap: Random IOPS vs. Retrieval Precision", fontsize=14, fontweight="bold", pad=15)
    max_iop = max([summaries[s]["io_ops_mean"] for s in systems] + [60])
    ax.set_xlim(-5, max_iop * 1.30)
    ax.set_ylim(0, 105)
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)

    # Shaded optimal sector
    ax.axvspan(-5, 40, ymin=0.70, ymax=1.0, color="#f0fdf4", alpha=0.7, zorder=1)
    ax.text(18, 98, "Optimal SSD Zone\n(High Recall, Bounded IOPS)", ha="center", va="top",
            fontweight="bold", color="#047857", fontsize=9.5)

    ax.legend(loc="center right", framealpha=0.95, edgecolor="#cbd5e1")
    plt.tight_layout()
    p8 = OUTPUT_DIR / "8_ssd_efficiency_tradeoff.png"
    plt.savefig(p8, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p8}")

    print("\n[SUCCESS] Generated all 8 publication-grade benchmark figures in output directory.")

if __name__ == "__main__":
    generate_plots()
