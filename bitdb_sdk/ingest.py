"""Production PDF extraction, semantic chunking, and batch ingestion for BitDB."""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .client import BitDBError, Collection, HttpClient, HttpCollection, PersistentClient
from .embeddings import EmbeddingFunction

_REF_SECTION_RE = re.compile(
    r"^(?:[0-9IVX]+[\.\)]\s*)?(?:references|bibliography|works cited|literature cited|references and notes)\b",
    re.IGNORECASE,
)

_HEADER_FOOTER_PATTERNS = (
    re.compile(r"^(?:ieee transactions|proceedings of|acm trans|springer|elsevier|nature|science|vldb|usenix|neurips|iclr|icml)", re.I),
    re.compile(r"^(?:arxiv:\d+\.\d+|preprint|under review|to appear in|submitted to)", re.I),
    re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s+of\s+\d+)$", re.I),
    re.compile(r"^[0-9]{1,4}$"),
    re.compile(r"^(?:copyright|\(c\)|all rights reserved|authorized licensed use|open access)", re.I),
    re.compile(r"^(?:issn|isbn|doi:)", re.I),
)

_BOT_BLOCKER_KEYWORDS = (
    "making sure you're not a bot",
    "challenge-form",
    "cf-browser-verification",
    "protect the server against the scourge of ai",
    "you must enable javascript to get past this challenge",
)

_LIGATURES = {
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "ft",
    "ﬆ": "st",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "`": "'",
    "—": "-",
    "–": "-",
    "−": "-",
    "•": "- ",
    "·": "*",
    "…": "...",
    "∗": "*",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])")


@dataclass(frozen=True)
class PDFChunk:
    """Single extracted and chunked passage from a PDF document."""

    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class IngestResult:
    """Summary telemetry returned after a PDF ingestion run."""

    collection: str
    files_found: int
    files_ingested: int
    files_skipped: int
    chunks_upserted: int
    collection_vectors: int
    elapsed_seconds: float


def _import_pymupdf():
    try:
        import pymupdf  # PyMuPDF >= 1.24

        return pymupdf
    except ImportError:
        try:
            import fitz  # Legacy PyMuPDF alias

            return fitz
        except ImportError as exc:
            raise ImportError(
                "PyMuPDF is required for PDF ingestion. Install it with: pip install pymupdf"
            ) from exc


def _load_rust_tokenizer():
    """Loads local MiniLM tokenizer.json if present for accurate token counting."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates = (
        repo_root / "BitDB" / "models" / "openvino_minilm" / "tokenizer.json",
        repo_root / "BitDB" / "models" / "local_minilm" / "tokenizer.json",
    )
    for cand in candidates:
        if cand.is_file():
            try:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(cand))
                tok.no_padding()
                tok.no_truncation()
                return tok
            except Exception:
                pass
    return None


def _clean_text_block(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"(\b[A-Za-z]{2,})-\s*\n\s*([a-z]{2,}\b)", r"\1\2", text)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def _is_header_or_footer(block_rect: Tuple[float, float, float, float], page_height: float, text: str) -> bool:
    _, y0, _, y1 = block_rect
    margin = max(42.0, page_height * 0.06)
    clean = text.strip()
    if (y1 <= margin) or (y0 >= page_height - margin):
        if len(clean) < 130:
            return True
        return any(pat.search(clean) for pat in _HEADER_FOOTER_PATTERNS)
    return False


def _is_reference_heading(text: str, page_num: int, total_pages: int) -> bool:
    if page_num < int(total_pages * 0.35):
        return False
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    if not lines:
        return False
    return len(lines[0]) < 60 and bool(_REF_SECTION_RE.match(lines[0]))


def _is_bot_or_corrupt(doc: Any) -> bool:
    if len(doc) == 0:
        return True
    sample = " ".join((doc[i].get_text() or "")[:600] for i in range(min(len(doc), 3))).lower()
    if any(kw in sample for kw in _BOT_BLOCKER_KEYWORDS):
        return True
    return len(sample.strip()) < 30


def _order_page_blocks(filtered_blocks: List[Tuple[Any, ...]], page_width: float) -> List[Tuple[Any, ...]]:
    mid_x = page_width / 2.0
    left_blocks, right_blocks, wide_blocks = [], [], []
    for b in filtered_blocks:
        bx0, bx1 = b[0], b[2]
        if bx1 <= mid_x + 18:
            left_blocks.append(b)
        elif bx0 >= mid_x - 18:
            right_blocks.append(b)
        else:
            wide_blocks.append(b)

    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        left_sorted = sorted(left_blocks, key=lambda b: b[1])
        right_sorted = sorted(right_blocks, key=lambda b: b[1])
        split_y = min(left_sorted[0][1], right_sorted[0][1])
        top_wide = sorted((w for w in wide_blocks if w[1] < split_y), key=lambda b: b[1])
        bottom_wide = sorted((w for w in wide_blocks if w[1] >= split_y), key=lambda b: b[1])
        return [*top_wide, *left_sorted, *right_sorted, *bottom_wide]

    return sorted(filtered_blocks, key=lambda b: (b[1], b[0]))


def _extract_clean_pages(doc: Any) -> List[Tuple[int, str]]:
    total_pages = len(doc)
    pages: List[Tuple[int, str]] = []
    seen_references = False

    for page_num in range(total_pages):
        if seen_references:
            break
        page = doc[page_num]
        rect = page.rect
        text_blocks = [b for b in page.get_text("blocks") if len(b) > 6 and b[6] == 0]

        filtered = []
        for b in text_blocks:
            if _is_header_or_footer((b[0], b[1], b[2], b[3]), rect.height, b[4]):
                continue
            if _is_reference_heading(b[4], page_num, total_pages):
                seen_references = True
                break
            filtered.append(b)

        if seen_references and not filtered:
            break

        ordered = _order_page_blocks(filtered, rect.width)
        if page_num == 0 and len(ordered) > 2:
            abstract_idx = next(
                (
                    i
                    for i, b in enumerate(ordered)
                    if re.search(r"^\s*(?:[0-9IVX]+\.?\s*)?abstract\b", b[4].strip(), re.I)
                ),
                -1,
            )
            if abstract_idx > 1:
                ordered = [ordered[0], *ordered[abstract_idx:]]

        clean_paras: List[str] = []
        for b in ordered:
            para = _clean_text_block(b[4])
            if len(para) < 35:
                continue
            alpha_ratio = sum(ch.isalpha() for ch in para) / max(len(para), 1)
            if alpha_ratio < 0.50:
                continue
            if page_num == 0 and ("@" in para or "email" in para.lower()) and len(para) < 220:
                continue
            clean_paras.append(para)

        if clean_paras:
            pages.append((page_num, "\n\n".join(clean_paras)))

    return pages


def _chunk_semantic_pages(
    pages: Sequence[Tuple[int, str]],
    target_tokens: int = 180,
    overlap_sentences: int = 1,
) -> List[PDFChunk]:
    tok = _load_rust_tokenizer()

    def count_tokens(txt: str) -> int:
        if tok is not None:
            try:
                enc = tok.encode(txt)
                return len(enc.ids) if hasattr(enc, "ids") else len(enc)
            except Exception:
                pass
        return len(txt.split()) * 4 // 3

    out: List[PDFChunk] = []
    carry_over = ""
    chunk_counter = 0

    for idx, (page_num, page_text) in enumerate(pages):
        is_last = idx == len(pages) - 1
        full_text = f"{carry_over} {page_text}".strip() if carry_over else page_text.strip()
        carry_over = ""
        if not full_text:
            continue

        sentences: List[str] = []
        for para in full_text.split("\n\n"):
            for sent in _SENTENCE_SPLIT_RE.split(para.strip()):
                s = sent.strip()
                if len(s) > 12:
                    sentences.append(s)

        if not sentences:
            continue

        cur_sents: List[str] = []
        cur_tokens = 0
        for sent in sentences:
            s_toks = count_tokens(sent)
            if cur_tokens + s_toks > target_tokens and cur_sents:
                chunk_txt = " ".join(cur_sents)
                if len(chunk_txt) >= 80:
                    out.append(PDFChunk(page=page_num, chunk_index=chunk_counter, text=chunk_txt))
                    chunk_counter += 1
                cur_sents = list(cur_sents[-overlap_sentences:]) if overlap_sentences > 0 else []
                cur_tokens = sum(count_tokens(s) for s in cur_sents)

            cur_sents.append(sent)
            cur_tokens += s_toks

        if cur_sents:
            if not is_last and cur_tokens < 60:
                carry_over = " ".join(cur_sents)
            else:
                chunk_txt = " ".join(cur_sents)
                if len(chunk_txt) >= 80:
                    out.append(PDFChunk(page=page_num, chunk_index=chunk_counter, text=chunk_txt))
                    chunk_counter += 1

    if len(carry_over) >= 40 and pages:
        out.append(PDFChunk(page=pages[-1][0], chunk_index=chunk_counter, text=carry_over))

    return out


def _fallback_word_chunks(doc: Any, target_words: int = 140, overlap_words: int = 25) -> List[PDFChunk]:
    """Word-window fallback for short, single-paragraph, or non-academic PDFs."""
    chunks: List[PDFChunk] = []
    chunk_counter = 0
    step = max(1, target_words - overlap_words)

    for page_num in range(len(doc)):
        raw = _clean_text_block(doc[page_num].get_text() or "")
        if len(raw) < 20:
            continue
        words = raw.split()
        if len(words) <= target_words:
            chunks.append(PDFChunk(page=page_num, chunk_index=chunk_counter, text=raw))
            chunk_counter += 1
            continue
        for i in range(0, len(words), step):
            part = " ".join(words[i : i + target_words]).strip()
            if len(part) >= 20:
                chunks.append(PDFChunk(page=page_num, chunk_index=chunk_counter, text=part))
                chunk_counter += 1
            if i + target_words >= len(words):
                break
    return chunks


def _extract_chunks_from_doc(
    doc: Any,
    target_tokens: int = 180,
    overlap_sentences: int = 1,
) -> List[PDFChunk]:
    if _is_bot_or_corrupt(doc):
        return []
    pages = _extract_clean_pages(doc)
    if pages:
        chunks = _chunk_semantic_pages(
            pages,
            target_tokens=target_tokens,
            overlap_sentences=overlap_sentences,
        )
        if chunks:
            return chunks
    return _fallback_word_chunks(doc)


def extract_pdf_chunks(
    pdf_path: Union[str, Path],
    target_tokens: int = 180,
    overlap_sentences: int = 1,
) -> List[PDFChunk]:
    """Extracts layout-aware semantic chunks from a PDF file."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pymupdf = _import_pymupdf()
    doc = pymupdf.open(str(path))
    try:
        return _extract_chunks_from_doc(
            doc,
            target_tokens=target_tokens,
            overlap_sentences=overlap_sentences,
        )
    finally:
        doc.close()


def extract_pdf_chunks_from_bytes(
    pdf_bytes: bytes,
    target_tokens: int = 180,
    overlap_sentences: int = 1,
) -> List[PDFChunk]:
    """Extracts layout-aware semantic chunks from in-memory PDF bytes."""
    pymupdf = _import_pymupdf()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        return _extract_chunks_from_doc(
            doc,
            target_tokens=target_tokens,
            overlap_sentences=overlap_sentences,
        )
    finally:
        doc.close()


def collect_pdf_files(target: Union[str, Path]) -> List[Path]:
    """Resolves a single PDF file or recursively discovers all PDFs in a directory."""
    path = Path(target).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {path.name}")
        return [path]
    if path.is_dir():
        return [
            p
            for p in sorted(path.rglob("*"))
            if p.is_file()
            and p.suffix.lower() == ".pdf"
            and not any(part.startswith(".") for part in p.relative_to(path).parts)
        ]
    raise ValueError(f"Unsupported path type: {path}")


def make_chunk_id(rel_path: str, page_num: int, chunk_idx: int) -> str:
    """Builds a deterministic chunk ID from relative document path, page, and chunk index."""
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "_", Path(rel_path).stem)[:24].strip("_") or "doc"
    return f"{stem}_{digest}_p{page_num}_c{chunk_idx}"


def ensure_collection(
    client: Union[HttpClient, PersistentClient],
    name: str,
    dimension: Optional[int] = None,
    metric: str = "cosine",
    quantization: str = "int8",
) -> Union[HttpCollection, Collection]:
    """Returns an existing collection or creates it with the given schema."""
    try:
        return client.get_collection(name)
    except BitDBError:
        return client.create_collection(
            name=name,
            dimension=dimension,
            metric=metric,
            quantization=quantization,
        )


class PDFIngestor:
    """Batch PDF ingestion pipeline for both HttpClient (server-side or client-side embedding) and PersistentClient."""

    def __init__(
        self,
        client: Union[HttpClient, PersistentClient],
        embedding_function: Optional[EmbeddingFunction] = None,
        batch_size: int = 64,
        target_tokens: int = 180,
        overlap_sentences: int = 1,
    ) -> None:
        if embedding_function is None and not isinstance(client, HttpClient):
            raise ValueError("embedding_function is required when using PersistentClient.")
        self.client = client
        self.embedding_function = embedding_function
        self.batch_size = max(1, int(batch_size))
        self.target_tokens = int(target_tokens)
        self.overlap_sentences = int(overlap_sentences)

    def ingest(
        self,
        source: Union[str, Path],
        collection_name: str = "cli",
        metric: str = "cosine",
        quantization: str = "int8",
        compact: bool = True,
        on_file: Optional[Callable[[int, int, str, int, Optional[str]], None]] = None,
    ) -> IngestResult:
        """Extracts, upserts (embedding on server when embedding_function is None), and optionally compacts."""
        t0 = time.perf_counter()
        target = Path(source).expanduser()
        pdfs = collect_pdf_files(target)
        if not pdfs:
            return IngestResult(
                collection=collection_name,
                files_found=0,
                files_ingested=0,
                files_skipped=0,
                chunks_upserted=0,
                collection_vectors=0,
                elapsed_seconds=time.perf_counter() - t0,
            )

        dim = self.embedding_function.dimension if self.embedding_function is not None else None
        col = ensure_collection(
            self.client,
            name=collection_name,
            dimension=dim,
            metric=metric,
            quantization=quantization,
        )

        base_root = target.parent if target.is_file() else target
        pending_ids: List[str] = []
        pending_docs: List[str] = []
        pending_metas: List[Dict[str, Any]] = []

        def flush() -> None:
            nonlocal pending_ids, pending_docs, pending_metas
            if not pending_ids:
                return
            vectors = self.embedding_function(pending_docs) if self.embedding_function is not None else None
            col.upsert(
                ids=pending_ids,
                embeddings=vectors,
                metadatas=pending_metas,
                documents=pending_docs,
            )
            pending_ids, pending_docs, pending_metas = [], [], []

        ingested_files = 0
        skipped_files = 0
        total_chunks = 0
        total_files = len(pdfs)

        for idx, pdf_path in enumerate(pdfs, start=1):
            rel = str(pdf_path.relative_to(base_root)).replace("\\", "/")
            try:
                chunks = extract_pdf_chunks(
                    pdf_path,
                    target_tokens=self.target_tokens,
                    overlap_sentences=self.overlap_sentences,
                )
            except Exception as exc:
                skipped_files += 1
                if on_file:
                    on_file(idx, total_files, rel, 0, str(exc))
                continue

            if not chunks:
                skipped_files += 1
                if on_file:
                    on_file(idx, total_files, rel, 0, "no extractable text")
                continue

            ingested_files += 1
            for chunk in chunks:
                pending_ids.append(make_chunk_id(rel, chunk.page, chunk.chunk_index))
                pending_docs.append(chunk.text)
                pending_metas.append(
                    {
                        "source": rel,
                        "filename": pdf_path.name,
                        "page": chunk.page,
                        "chunk": chunk.chunk_index,
                    }
                )
                total_chunks += 1
                if len(pending_ids) >= self.batch_size:
                    flush()

            if on_file:
                on_file(idx, total_files, rel, len(chunks), None)

        flush()

        if compact and total_chunks > 0:
            col.compact(recalibrate_hyperplanes=True)

        stats = col.stats()
        return IngestResult(
            collection=collection_name,
            files_found=total_files,
            files_ingested=ingested_files,
            files_skipped=skipped_files,
            chunks_upserted=total_chunks,
            collection_vectors=int(stats.get("active_vectors", 0)),
            elapsed_seconds=time.perf_counter() - t0,
        )


def ingest_pdfs(
    client: Union[HttpClient, PersistentClient],
    embedding_function: Optional[EmbeddingFunction],
    source: Union[str, Path],
    collection_name: str = "cli",
    **kwargs: Any,
) -> IngestResult:
    """Convenience helper wrapping `PDFIngestor`."""
    batch_size = kwargs.pop("batch_size", 64)
    target_tokens = kwargs.pop("target_tokens", 180)
    overlap_sentences = kwargs.pop("overlap_sentences", 1)
    ingestor = PDFIngestor(
        client=client,
        embedding_function=embedding_function,
        batch_size=batch_size,
        target_tokens=target_tokens,
        overlap_sentences=overlap_sentences,
    )
    return ingestor.ingest(source=source, collection_name=collection_name, **kwargs)
