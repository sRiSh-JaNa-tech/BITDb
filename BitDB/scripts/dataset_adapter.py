"""
dataset_adapter.py — Academic Research Paper Dataset Adapter for BitDB.

Specifically designed for academic vector search corpora (SSDs, ANN, Vector DBs, AI papers).
Provides:
  1. Layout-aware two-column PDF block extraction in natural reading order.
  2. Automatic Reference/Bibliography cutoff (eliminates citation lists from polluting the vector space).
  3. Running header & footer removal (drops journal titles, page numbers, disclaimers).
  4. De-hyphenation across line breaks and typographic ligature normalization (fi, fl, ffi).
  5. Sentence-boundary-aware semantic chunking (target ~180 tokens with 1-sentence overlap, no sliced sentences).
  6. Automatic quarantine of bot-blocked/corrupted downloads.

REMOVAL / TOGGLE:
  - To disable: set environment variable BITDB_DATASET_ADAPTER=0
  - To remove completely: simply delete this file or remove the 3-line hook in pdf_extractor.py / vendor.py.
  - To restore quarantined files: python dataset_adapter.py --restore
"""

import os
import re
import sys
import shutil
import unicodedata
from pathlib import Path

# Auto-discover and load .env if present
def _auto_load_env():
    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / ".env",
        here.parent / ".env",
        here.parent.parent / ".env",
        here.parent.parent / "BitDB-Workbench" / ".env",
    ]
    for c in candidates:
        if c.is_file():
            try:
                with open(c, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip()
                            if k and k not in os.environ:
                                os.environ[k] = v
            except Exception:
                pass
            break

_auto_load_env()

# ─────────────────────────────────────────────────────────────────────────────
# Regex & Normalization Patterns
# ─────────────────────────────────────────────────────────────────────────────

REF_SECTION_REGEX = re.compile(
    r'^(?:[0-9IVX]+[\.\)]\s*)?(?:references|bibliography|works cited|literature cited|references and notes)\b',
    re.IGNORECASE
)

HEADER_FOOTER_PATTERNS = [
    re.compile(r'^(?:ieee transactions|proceedings of|acm trans|springer|elsevier|nature|science|vldb|usenix|neurips|iclr|icml)', re.I),
    re.compile(r'^(?:arxiv:\d+\.\d+|preprint|under review|to appear in|submitted to)', re.I),
    re.compile(r'^(?:page\s+\d+(\s+of\s+\d+)?|\d+\s+of\s+\d+)$', re.I),
    re.compile(r'^[0-9]{1,4}$'),  # Standalone page numbers
    re.compile(r'^(?:copyright|\(c\)|all rights reserved|authorized licensed use|open access)', re.I),
    re.compile(r'^(?:issn|isbn|doi:)', re.I),
]

LIGATURES = {
    'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff', 'ﬃ': 'ffi', 'ﬄ': 'ffl',
    'ﬅ': 'ft', 'ﬆ': 'st',
    '“': '"', '”': '"', '‘': "'", '’': "'", '`': "'",
    '—': '-', '–': '-', '−': '-',
    '•': '- ', '·': '*', '…': '...', '∗': '*',
    '\u00a0': ' ', '\u200b': '', '\ufeff': '',
}

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

BOT_BLOCKER_KEYWORDS = [
    "making sure you're not a bot",
    "challenge-form",
    "cf-browser-verification",
    "protect the server against the scourge of ai",
    "you must enable javascript to get past this challenge",
    "loading...\n[image]",
]

# ─────────────────────────────────────────────────────────────────────────────
# Academic Dataset Adapter Class
# ─────────────────────────────────────────────────────────────────────────────

class AcademicDatasetAdapter:
    """Pluggable adapter for academic PDF dataset ingestion and chunking."""

    _carry_over_buffer = ""
    _current_doc_pages = 0
    _current_page_idx = 0
    _fast_tokenizer = None

    @classmethod
    def reset_document(cls, total_pages: int = 0):
        cls._carry_over_buffer = ""
        cls._current_doc_pages = total_pages
        cls._current_page_idx = 0

    @classmethod
    def is_bot_or_corrupt(cls, filepath: str) -> bool:
        """Checks if a PDF is a bot-blocker HTML page or corrupted download."""
        try:
            sz = os.path.getsize(filepath)
            if sz < 1000:
                return True
            import fitz
            doc = fitz.open(filepath)
            if len(doc) == 0:
                doc.close()
                return True
            txt = ""
            for p in doc[:min(len(doc), 3)]:
                txt += p.get_text()[:600] + " "
            doc.close()
            txt_lower = txt.lower()
            for kw in BOT_BLOCKER_KEYWORDS:
                if kw in txt_lower:
                    return True
            if len(txt.strip()) < 50:
                return True
            return False
        except Exception:
            return True

    @classmethod
    def clean_text_block(cls, raw_text: str) -> str:
        """Cleans and standardizes raw text from a PDF block."""
        if not raw_text:
            return ""
        text = unicodedata.normalize('NFKC', raw_text)
        for k, v in LIGATURES.items():
            text = text.replace(k, v)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        # De-hyphenate words broken across line breaks (e.g. "approxi-\n mate" -> "approximate")
        text = re.sub(r'(\b[A-Za-z]{2,})-\s*\n\s*([a-z]{2,}\b)', r'\1\2', text)
        # Rejoin soft line wraps within paragraph into continuous flowing text
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        para = ' '.join(lines)
        para = re.sub(r'\s+', ' ', para).strip()
        return para

    @classmethod
    def is_header_or_footer(cls, block_rect, page_rect, block_text: str) -> bool:
        """Detects whether a block is in the header/footer margin or matches boilerplate."""
        x0, y0, x1, y1 = block_rect
        h = page_rect.height
        margin_top = max(42.0, h * 0.06)
        margin_bot = max(42.0, h * 0.06)
        clean = block_text.strip()
        is_margin = (y1 <= margin_top) or (y0 >= h - margin_bot)
        if is_margin:
            if len(clean) < 130:
                return True
            for pat in HEADER_FOOTER_PATTERNS:
                if pat.search(clean):
                    return True
        return False

    @classmethod
    def is_reference_heading(cls, text: str, page_num: int, total_pages: int) -> bool:
        """Detects the start of the References / Bibliography section."""
        # References rarely appear before the 35% mark of an academic paper
        if page_num < int(total_pages * 0.35):
            return False
        lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
        if not lines:
            return False
        first_line = lines[0]
        if len(first_line) < 60 and REF_SECTION_REGEX.match(first_line):
            return True
        return False

    @classmethod
    def extract_pages(cls, filepath: str) -> list:
        """
        Layout-aware, clean academic PDF extraction.
        Returns list of (page_num, clean_page_text) tuples.
        """
        if not os.path.exists(filepath):
            return []

        # Check for bot blocker or corrupted PDF
        if cls.is_bot_or_corrupt(filepath):
            print(f"[AcademicAdapter] Skipping corrupt/bot-blocked PDF: {os.path.basename(filepath)}")
            return []

        try:
            import fitz
        except ImportError:
            print("[AcademicAdapter] PyMuPDF (fitz) required for extraction.")
            return []

        try:
            doc = fitz.open(filepath)
        except Exception as e:
            print(f"[AcademicAdapter] Error opening {filepath}: {e}")
            return []

        total_pages = len(doc)
        cls.reset_document(total_pages)
        pages = []
        seen_references = False

        for page_num in range(total_pages):
            if seen_references:
                break

            page = doc[page_num]
            rect = page.rect
            W, H = rect.width, rect.height
            mid_x = W / 2.0

            raw_blocks = page.get_text("blocks")
            text_blocks = [b for b in raw_blocks if b[6] == 0]

            filtered_blocks = []
            for b in text_blocks:
                b_rect = (b[0], b[1], b[2], b[3])
                b_text = b[4]
                if cls.is_header_or_footer(b_rect, rect, b_text):
                    continue
                if cls.is_reference_heading(b_text, page_num, total_pages):
                    seen_references = True
                    break
                filtered_blocks.append(b)

            if seen_references and not filtered_blocks:
                break

            # Two-column layout detection and sorting
            left_blocks = []
            right_blocks = []
            wide_blocks = []

            for b in filtered_blocks:
                bx0, by0, bx1, by1 = b[0], b[1], b[2], b[3]
                if bx1 <= mid_x + 18:
                    left_blocks.append(b)
                elif bx0 >= mid_x - 18:
                    right_blocks.append(b)
                else:
                    wide_blocks.append(b)

            is_two_col = len(left_blocks) >= 2 and len(right_blocks) >= 2
            if is_two_col:
                left_sorted = sorted(left_blocks, key=lambda b: b[1])
                right_sorted = sorted(right_blocks, key=lambda b: b[1])
                top_wide = [w for w in wide_blocks if w[1] < min(left_sorted[0][1], right_sorted[0][1])]
                bottom_wide = [w for w in wide_blocks if w not in top_wide]

                ordered_blocks = []
                ordered_blocks.extend(sorted(top_wide, key=lambda b: b[1]))
                ordered_blocks.extend(left_sorted)
                ordered_blocks.extend(right_sorted)
                ordered_blocks.extend(sorted(bottom_wide, key=lambda b: b[1]))
            else:
                ordered_blocks = sorted(filtered_blocks, key=lambda b: (b[1], b[0]))

            # On page 0: isolate Title and Abstract, skipping author lists & affiliations
            if page_num == 0 and len(ordered_blocks) > 2:
                abstract_idx = -1
                for idx, b in enumerate(ordered_blocks):
                    if re.search(r'^\s*(?:[0-9IVX]+\.?\s*)?abstract\b', b[4].strip(), re.I):
                        abstract_idx = idx
                        break
                if abstract_idx > 1:
                    ordered_blocks = [ordered_blocks[0]] + ordered_blocks[abstract_idx:]

            clean_paras = []
            for b in ordered_blocks:
                para = cls.clean_text_block(b[4])
                if len(para) < 35:
                    continue
                # Filter out pure math / tabular noise: require at least 50% letters
                alpha_ratio = sum(c.isalpha() for c in para) / max(len(para), 1)
                if alpha_ratio < 0.50:
                    continue
                # Filter author affiliation/email blocks on page 0
                if page_num == 0 and ('@' in para or 'email' in para.lower()) and len(para) < 220:
                    continue
                clean_paras.append(para)

            if clean_paras:
                pages.append((page_num, '\n\n'.join(clean_paras)))

        doc.close()
        return pages

    @classmethod
    def _count_tokens(cls, text: str) -> int:
        """Token count using fast Rust tokenizer directly if available, otherwise heuristic."""
        if cls._fast_tokenizer is None:
            script_dir = Path(__file__).resolve().parent
            candidates = [
                script_dir / ".." / "models" / "openvino_minilm" / "tokenizer.json",
                script_dir / ".." / "models" / "local_minilm" / "tokenizer.json",
            ]
            for c in candidates:
                if c.is_file():
                    try:
                        from tokenizers import Tokenizer
                        tok = Tokenizer.from_file(str(c))
                        tok.no_padding()
                        tok.no_truncation()
                        cls._fast_tokenizer = tok
                        break
                    except Exception:
                        pass

        if cls._fast_tokenizer is not None and hasattr(cls._fast_tokenizer, "encode"):
            try:
                enc = cls._fast_tokenizer.encode(text)
                return len(enc.ids) if hasattr(enc, "ids") else len(enc)
            except Exception:
                pass
        return len(text.split()) * 4 // 3

    @classmethod
    def chunk_text_with_offsets(cls, text: str, target_tokens: int = 180, max_tokens: int = 240, overlap_sentences: int = 1) -> list:
        """
        Sentence-boundary-aware semantic chunker.
        Always chunks along full sentence boundaries.
        Maintains cross-page sentence carry-over buffer.
        Returns list of (chunk_text, 0, byte_length) tuples matching embed.cpp.
        """
        cls._current_page_idx += 1
        is_last_page = (cls._current_doc_pages > 0 and cls._current_page_idx >= cls._current_doc_pages)

        # Prepend carry-over from previous page
        if cls._carry_over_buffer:
            full_text = (cls._carry_over_buffer + " " + text).strip()
            cls._carry_over_buffer = ""
        else:
            full_text = text.strip()

        if not full_text:
            return []

        # Split into paragraphs, then into sentences
        paragraphs = full_text.split("\n\n")
        sentences = []
        for p in paragraphs:
            s_list = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'\(\[])', p.strip())
            for s in s_list:
                s = s.strip()
                if len(s) > 12:
                    sentences.append(s)

        if not sentences:
            return []

        chunks = []
        cur_chunk_sents = []
        cur_tokens = 0

        for sent in sentences:
            s_tokens = cls._count_tokens(sent)

            # If adding this sentence exceeds target budget, flush current chunk
            if cur_tokens + s_tokens > target_tokens and cur_chunk_sents:
                chunk_txt = " ".join(cur_chunk_sents)
                if len(chunk_txt) >= 80:
                    chunks.append((chunk_txt, 0, len(chunk_txt.encode('utf-8'))))

                # Retain overlap sentence for continuity
                overlap = cur_chunk_sents[-overlap_sentences:] if overlap_sentences > 0 else []
                cur_chunk_sents = list(overlap)
                cur_tokens = sum(cls._count_tokens(s) for s in cur_chunk_sents)

            cur_chunk_sents.append(sent)
            cur_tokens += s_tokens

        # Handle trailing sentences at page end
        if cur_chunk_sents:
            if not is_last_page and cur_tokens < 60:
                # Carry over short incomplete tail to next page
                cls._carry_over_buffer = " ".join(cur_chunk_sents)
            else:
                chunk_txt = " ".join(cur_chunk_sents)
                if len(chunk_txt) >= 80:
                    chunks.append((chunk_txt, 0, len(chunk_txt.encode('utf-8'))))

        return chunks

# ─────────────────────────────────────────────────────────────────────────────
# Quarantine & Corpus Management Utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_ingestor_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    return (script_dir / ".." / "ingestor").resolve()

def get_quarantine_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    return (script_dir / ".." / ".quarantine").resolve()

def quarantine_corrupt_files():
    """Identifies and moves bot-blocked / corrupted PDFs into BitDB/.quarantine/ folder."""
    ingestor = get_ingestor_dir()
    quarantine_dir = get_quarantine_dir()
    quarantine_dir.mkdir(exist_ok=True)

    pdfs = list(ingestor.rglob("*.pdf"))
    quarantined = []

    for p in pdfs:
        if AcademicDatasetAdapter.is_bot_or_corrupt(str(p)):
            rel = p.relative_to(ingestor)
            dest = quarantine_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
            quarantined.append((p.name, str(dest)))
            print(f"[*] Quarantined corrupt/bot-blocked file: {p.name}")

    print(f"\nDone. Quarantined {len(quarantined)} files into {quarantine_dir}")
    return quarantined

def restore_quarantined_files():
    """Restores all quarantined files back to their original locations in ingestor/."""
    ingestor = get_ingestor_dir()
    quarantine_dir = get_quarantine_dir()
    if not quarantine_dir.exists():
        print("[*] No .quarantine directory found.")
        return

    q_files = list(quarantine_dir.rglob("*.pdf"))
    restored = 0
    for q in q_files:
        rel = q.relative_to(quarantine_dir)
        dest = ingestor / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(q), str(dest))
        restored += 1
        print(f"[*] Restored: {rel}")

    shutil.rmtree(quarantine_dir, ignore_errors=True)
    print(f"\nDone. Restored {restored} files from quarantine.")

def audit_corpus():
    """Scans all PDFs and prints a comprehensive health and cleanliness report."""
    ingestor = get_ingestor_dir()
    pdfs = list(ingestor.rglob("*.pdf"))
    print(f"=== Auditing BitDB Corpus: {len(pdfs)} PDFs in {ingestor} ===")

    corrupt = 0
    clean = 0
    for p in pdfs:
        if ".quarantine" in p.parts:
            continue
        if AcademicDatasetAdapter.is_bot_or_corrupt(str(p)):
            corrupt += 1
            print(f"  [CORRUPT/BOT-BLOCKED] {p.name} ({p.stat().st_size} bytes)")
        else:
            clean += 1

    print(f"\nAudit Summary:")
    print(f"  Clean / Valid PDFs: {clean}")
    print(f"  Corrupt / Bot-Blocked PDFs: {corrupt}")

# ─────────────────────────────────────────────────────────────────────────────
# CLI Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Academic Dataset Adapter for BitDB")
    parser.add_argument("--audit", action="store_true", help="Audit all PDFs for corruption/bot-blockers")
    parser.add_argument("--quarantine", action="store_true", help="Quarantine corrupt/bot-blocked PDFs")
    parser.add_argument("--restore", action="store_true", help="Restore quarantined PDFs")
    parser.add_argument("--preview", type=str, help="Preview clean extraction and chunking of a PDF file")

    args = parser.parse_args()

    if args.audit:
        audit_corpus()
    elif args.quarantine:
        quarantine_corrupt_files()
    elif args.restore:
        restore_quarantined_files()
    elif args.preview:
        p = Path(args.preview)
        if not p.is_file():
            # Search in ingestor
            matches = list(get_ingestor_dir().rglob(f"*{args.preview}*"))
            if matches:
                p = matches[0]
        pages = AcademicDatasetAdapter.extract_pages(str(p))
        print(f"Extracted {len(pages)} clean pages from {p.name}")
        chunks = []
        for pnum, ptxt in pages:
            chs = AcademicDatasetAdapter.chunk_text_with_offsets(ptxt)
            chunks.extend(chs)
        print(f"Generated {len(chunks)} semantic chunks:")
        for idx, ch in enumerate(chunks[:5]):
            print(f"\n--- Chunk {idx} ({len(ch[0].split())} words) ---")
            print(ch[0])
    else:
        parser.print_help()
