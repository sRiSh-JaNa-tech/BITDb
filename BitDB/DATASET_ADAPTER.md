# 🔌 BitDB Academic Dataset Adapter

A pluggable, zero-footprint dataset preprocessing and cleaning adapter built specifically for academic vector search research papers (SSDs, ANN, Vector Databases, and AI Literature).

---

## 🌟 What This Adapter Does

1. **Two-Column Reading Order**: Uses PyMuPDF geometric bounding boxes to extract two-column IEEE/ACM/NeurIPS papers column-by-column without cross-column word bleed.
2. **Automatic Reference Cutoff**: Detects `References` / `Bibliography` section headings and cleanly drops subsequent pages, preventing thousands of noisy citation lists (`[1] Author, "Title"...`) from entering the vector database.
3. **De-Hyphenation & Ligatures**: Reconnects hyphenated words broken across lines (`approxi-\n mate` $\rightarrow$ `approximate`) and normalizes typographics ligatures (`ﬁ` $\rightarrow$ `fi`, `ﬂ` $\rightarrow$ `fl`, `ﬃ` $\rightarrow$ `ffi`, `“ ”` $\rightarrow$ `"`).
4. **Sentence-Aware Semantic Chunking**: Chunks along full sentence boundaries (target ~180 tokens with 1-sentence overlap). Eliminates words or sentences sliced mid-thought.
5. **Corpus Quarantine**: Quarantines bot-blocked HTML error downloads and zero-text PDFs into `BitDB/.quarantine/`.

---

## 🚀 How to Use

### 1. Audit Dataset Health
Scans all PDFs in `ingestor/` and reports corruption / bot-blocker status:
```bash
python BitDB/scripts/dataset_adapter.py --audit
```

### 2. Preview Clean Chunks on Any Paper
View before-and-after clean extraction and semantic chunks for any paper:
```bash
python BitDB/scripts/dataset_adapter.py --preview "Diskann"
```

### 3. Quarantine / Restore Corrupt Downloads
- Move bot-blocked / corrupt PDFs out of `ingestor/` into `BitDB/.quarantine/`:
  ```bash
  python BitDB/scripts/dataset_adapter.py --quarantine
  ```
- Put them back anytime:
  ```bash
  python BitDB/scripts/dataset_adapter.py --restore
  ```

---

## 🎛️ How to Toggle On / Off (Without Removing Code)

The adapter is controlled via the `BITDB_DATASET_ADAPTER` environment variable:

- **Disable (Use Standard Default Ingestion)**:
  - PowerShell: `$env:BITDB_DATASET_ADAPTER="0"`
  - CMD / Bat: `set BITDB_DATASET_ADAPTER=0`
- **Enable (Use Academic Dataset Adapter - Default)**:
  - PowerShell: `$env:BITDB_DATASET_ADAPTER="1"`
  - CMD / Bat: `set BITDB_DATASET_ADAPTER=1`

---

## 🗑️ How to Remove Completely (After Testing)

If you ever want to remove this adapter entirely from the repository:
1. Delete `BitDB/scripts/dataset_adapter.py`.
2. Delete this file (`BitDB/DATASET_ADAPTER.md`).

The hooks in [`pdf_extractor.py`](file:///c:/Users/srish/Desktop/BitDB/BitDB/scripts/pdf_extractor.py) and [`vendor.py`](file:///c:/Users/srish/Desktop/BitDB/BitDB/scripts/vendor.py) are wrapped in `try ... except ImportError: pass` blocks and will automatically fall back to standard stock behavior with **zero crashes and zero errors**.
