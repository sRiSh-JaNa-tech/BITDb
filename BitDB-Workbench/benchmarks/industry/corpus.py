"""
Corpus & Vector Extractor for BitDB Industry Benchmarks
Extracts 11,470 authentic 384-dimensional vectors and passages from BitDB binary files
(chunk_store.bin, doc_catalog.bin, pdf_text.bin) for unified multi-engine benchmarking.
"""

import os
import sys
import struct
import json
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import numpy as np

# Discover project root
CURRENT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = CURRENT_DIR.parent
WORKBENCH_DIR = BENCHMARK_DIR.parent
WORKSPACE_ROOT = WORKBENCH_DIR.parent

DATA_STORAGE_DIR = WORKSPACE_ROOT / "BitDB" / "DataStorage"
CACHE_DIR = WORKBENCH_DIR / "industry_data"

DIMS = 384
EXTENT_BYTES = 131072
EXTENT_CAPACITY = 283
META_OFFSET_IN_EXTENT = 122768

class CorpusManager:
    _instance = None

    def __init__(self, data_dir: Optional[Path] = None, cache_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir or DATA_STORAGE_DIR)
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings: Optional[np.ndarray] = None      # shape (N, 384), float32 normalized
        self.raw_int8: Optional[np.ndarray] = None        # shape (N, 384), int8
        self.metadata: List[Dict[str, Any]] = []          # len N
        self.doc_catalog: Dict[int, str] = {}             # doc_id -> filename

        self._embedder = None

    @classmethod
    def get_instance(cls) -> "CorpusManager":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load_or_extract()
        return cls._instance

    def load_or_extract(self, force_extract: bool = False) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Loads cached corpus or extracts directly from BitDB binary files."""
        embs_cache = self.cache_dir / "corpus_embeddings.npy"
        int8_cache = self.cache_dir / "corpus_int8.npy"
        meta_cache = self.cache_dir / "corpus_metadata.json"

        chunk_store = self.data_dir / "chunk_store.bin"
        cache_files = [embs_cache, int8_cache, meta_cache]
        cache_fresh = all(p.exists() for p in cache_files) and (
            not chunk_store.exists()
            or min(p.stat().st_mtime for p in cache_files) >= chunk_store.stat().st_mtime
        )

        if not force_extract and cache_fresh:
            self.embeddings = np.load(embs_cache)
            self.raw_int8 = np.load(int8_cache)
            with open(meta_cache, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            return self.embeddings, self.metadata

        return self.extract_from_binaries()

    def extract_from_binaries(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        chunk_store_path = self.data_dir / "chunk_store.bin"
        doc_catalog_path = self.data_dir / "doc_catalog.bin"
        pdf_text_path = self.data_dir / "pdf_text.bin"

        if not chunk_store_path.exists():
            raise FileNotFoundError(f"chunk_store.bin not found at {chunk_store_path}")

        # 1. Load Document Catalog
        self.doc_catalog = {}
        if doc_catalog_path.exists():
            with open(doc_catalog_path, "rb") as f:
                hdr = f.read(8)
                if len(hdr) >= 8:
                    num_docs, _ = struct.unpack("<II", hdr)
                    for _ in range(num_docs):
                        entry = f.read(256)
                        if len(entry) < 256:
                            break
                        doc_id, page_cnt, start_off, chk_cnt, is_del, fsz, lwt, fname_bytes = struct.unpack("<IIQIIQQ216s", entry)
                        fname = fname_bytes.split(b"\x00")[0].decode("utf-8", errors="replace")
                        self.doc_catalog[doc_id] = fname

        # 2. Extract Extents
        file_size = chunk_store_path.stat().st_size
        num_extents = file_size // EXTENT_BYTES

        all_int8_list = []
        all_metadata_list = []
        seen_offsets = set()  # fuzzy-duplicated chunks appear in several extents
        keep_rows = []
        row_base = 0

        with open(chunk_store_path, "rb") as fc, open(pdf_text_path, "rb") as ft:
            for ext_idx in range(num_extents):
                base_offset = ext_idx * EXTENT_BYTES

                # Read ExtentHeader: extent_id(4), record_count(4), next_ext(4)
                fc.seek(base_offset)
                hdr_bytes = fc.read(12)
                if len(hdr_bytes) < 12:
                    break
                _, rec_count, _ = struct.unpack("<III", hdr_bytes)
                if rec_count == 0 or rec_count > EXTENT_CAPACITY:
                    continue

                # Read Embeddings: offset base_offset + 14096
                fc.seek(base_offset + 14096)
                emb_bytes = fc.read(rec_count * DIMS)
                ext_embs = np.frombuffer(emb_bytes, dtype=np.int8).reshape(rec_count, DIMS)
                all_int8_list.append(ext_embs)
                ext_row_base = row_base
                row_base += rec_count


                # Read Metadata: offset base_offset + 122768
                fc.seek(base_offset + META_OFFSET_IN_EXTENT)
                meta_block = fc.read(rec_count * 28)
                for r in range(rec_count):
                    m_bytes = meta_block[r*28 : (r+1)*28]
                    txt_off, txt_len, doc_id, page_num, chk_idx, sig = struct.unpack("<QIIIII", m_bytes)
                    if txt_off in seen_offsets:
                        continue
                    seen_offsets.add(txt_off)
                    keep_rows.append(ext_row_base + r)

                    # Extract passage text
                    ft.seek(txt_off)
                    passage = ft.read(txt_len).decode("utf-8", errors="replace")

                    all_metadata_list.append({
                        "chunk_id": len(all_metadata_list),
                        "doc_id": doc_id,
                        "filename": self.doc_catalog.get(doc_id, f"Document_{doc_id}.pdf"),
                        "page_num": page_num,
                        "chunk_idx": chk_idx,
                        "text_offset": txt_off,
                        "text_length": txt_len,
                        "signature": sig,
                        "passage": passage
                    })

        if not all_int8_list:
            raise RuntimeError("No records found in chunk_store.bin")

        self.raw_int8 = np.vstack(all_int8_list)[np.array(keep_rows, dtype=np.int64)]
        # Normalize to float32 unit vectors
        float_embs = self.raw_int8.astype(np.float32) / 127.0
        norms = np.linalg.norm(float_embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = (float_embs / norms).astype(np.float32)
        self.metadata = all_metadata_list

        # Save Cache
        np.save(self.cache_dir / "corpus_embeddings.npy", self.embeddings)
        np.save(self.cache_dir / "corpus_int8.npy", self.raw_int8)
        with open(self.cache_dir / "corpus_metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False)

        return self.embeddings, self.metadata

    def is_index_fresh(self, *index_files: Path) -> bool:
        """True only if every index file exists and is at least as new as the corpus cache.
        Prevents baseline engines from silently loading indices built on an older corpus."""
        corpus_file = self.cache_dir / "corpus_embeddings.npy"
        if not corpus_file.exists():
            return False
        corpus_mtime = corpus_file.stat().st_mtime
        for p in index_files:
            p = Path(p)
            if not p.exists() or p.stat().st_mtime < corpus_mtime:
                return False
        return True

    def embed_query(self, query: str) -> np.ndarray:
        """Embeds a natural language query into a 384-dimensional unit vector."""
        if not hasattr(self, "_query_cache"):
            self._query_cache = {}
        if query in self._query_cache:
            return self._query_cache[query]
            
        if self._embedder is None:
            # We must use the exact same embedding logic as C++ (which runs in the bitdb venv and uses OpenVINO).
            # To guarantee this, we spawn a subprocess using the venv python.
            venv_python = WORKSPACE_ROOT / "BitDB" / "bitdb" / "Scripts" / "python.exe"
            scripts_dir = WORKSPACE_ROOT / "BitDB" / "scripts"
            
            def _venv_embed(text: str) -> np.ndarray:
                import subprocess, json
                
                script = f"""
import sys, json
sys.path.insert(0, r'{scripts_dir}')
import vendor
vec = vendor.embed_chunks([{json.dumps(text)}])[0]
print(json.dumps(vec))
"""
                try:
                    # Run the script in the venv
                    res = subprocess.run([str(venv_python), "-c", script], 
                                       capture_output=True, text=True, check=True)
                    
                    # Extract the JSON array from the output (ignoring vendor.py prints)
                    out = res.stdout.strip()
                    json_str = out.split('\n')[-1].strip()
                    vec_int8 = np.array(json.loads(json_str), dtype=np.int8)
                    return vec_int8.astype(np.float32) / 127.0
                except Exception as e:
                    print(f"Subprocess embed failed: {e}\nOutput was: {res.stdout if 'res' in locals() else 'None'}")
                    raise
            
            self._embedder = _venv_embed

        q_vec = self._embedder(query)
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec = q_vec / norm
        
        float_vec = q_vec.astype(np.float32)
        self._query_cache[query] = float_vec
        return float_vec
