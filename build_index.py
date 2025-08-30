#!/usr/bin/env python3
"""
build_index.py
Reads PDFs -> page-aware, sentence-aware chunking -> embeds -> saves:
- artifacts/index.npz   (numpy array of embeddings)
- artifacts/meta.jsonl  (one JSON per chunk with pdf, chunk_id, page_start, page_end, text)

Usage:
  python build_index.py --pdf_dir data --out artifacts/index.npz --meta artifacts/meta.jsonl
"""

import argparse, os, json
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Try sentence tokenization; fall back cleanly if NLTK is unavailable.
_USE_SENTENCES = True
try:
    import nltk
    nltk.download("punkt", quiet=True)
    from nltk.tokenize import sent_tokenize
except Exception:
    _USE_SENTENCES = False


def extract_pages_from_pdf(path: str) -> List[str]:
    """Return list[str] of page texts (index 0 = page 1 conceptually)."""
    reader = PdfReader(path)
    return [(page.extract_text() or "") for page in reader.pages]


def chunk_text_words(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Simple word-based sliding window with overlap (per text block)."""
    words = text.split()
    chunks, i = [], 0
    step = max(1, chunk_size - overlap)
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
        i += step
    return chunks


def chunk_pages_sentence_aware(
        pages: List[str],
        max_words: int = 180,
        overlap_words: int = 40
) -> List[Tuple[str, int, int]]:
    """
    Sentence-aware chunking across pages.
    Returns list of (chunk_text, page_start, page_end).

    If NLTK isn't available, falls back to per-page word chunking (still records page numbers).
    """
    if not pages:
        return []

    if _USE_SENTENCES:
        sent_stream: List[Tuple[int, str]] = []
        for pageno, txt in enumerate(pages, start=1):
            for s in sent_tokenize(txt):
                s = s.strip()
                if s:
                    sent_stream.append((pageno, s))

        chunks: List[Tuple[str, int, int]] = []
        current_sents: List[str] = []
        current_pages: set = set()
        word_count = 0

        def flush_with_overlap():
            nonlocal current_sents, current_pages, word_count
            if not current_sents: return
            text = " ".join(current_sents)
            p_start, p_end = min(current_pages), max(current_pages)
            chunks.append((text, p_start, p_end))
            tail_words = " ".join(text.split()[-overlap_words:])
            current_sents = [tail_words] if tail_words else []
            current_pages = {p_end} if tail_words else set()
            word_count = len(tail_words.split()) if tail_words else 0

        for pg, sent in sent_stream:
            n = len(sent.split())
            if current_sents and word_count + n > max_words:
                flush_with_overlap()
            current_sents.append(sent)
            current_pages.add(pg)
            word_count += n

        if current_sents:
            text = " ".join(current_sents)
            p_start, p_end = min(current_pages or {1}), max(current_pages or {1})
            chunks.append((text, p_start, p_end))

        return chunks

    # Fallback: per-page word-based chunks
    out: List[Tuple[str, int, int]] = []
    for pageno, txt in enumerate(pages, start=1):
        for ch in chunk_text_words(txt, max_words, overlap_words):
            out.append((ch, pageno, pageno))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_dir", required=True, help="Folder with PDFs")
    ap.add_argument("--out", required=True, help="Path to save embeddings (npz)")
    ap.add_argument("--meta", required=True, help="Path to save metadata (jsonl)")
    ap.add_argument("--chunk_size", type=int, default=180, help="~words per chunk")
    ap.add_argument("--overlap", type=int, default=40, help="overlap words between chunks")
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="sentence-transformers model name")
    args = ap.parse_args()

    pdfs = [str(Path(args.pdf_dir) / p) for p in os.listdir(args.pdf_dir) if p.lower().endswith(".pdf")]
    if not pdfs:
        print(f"No PDFs found in {args.pdf_dir}. Add some and rerun.")
        return

    print(f"Loading embedding model: {args.model}")
    model = SentenceTransformer(args.model)
    print("Chunking mode:", "sentence-aware (page-aware)" if _USE_SENTENCES else "word-based (per-page)")

    all_chunks: List[str] = []
    metas: List[Dict] = []

    for pdf in tqdm(pdfs, desc="Reading PDFs"):
        pages = extract_pages_from_pdf(pdf)
        if not any(x.strip() for x in pages): continue
        chunks = chunk_pages_sentence_aware(pages, args.chunk_size, args.overlap)
        for idx, (ch_text, p_start, p_end) in enumerate(chunks):
            metas.append({
                "pdf": os.path.basename(pdf),
                "chunk_id": idx,
                "page_start": p_start,
                "page_end": p_end,
                "text": ch_text[:2000]
            })
            all_chunks.append(ch_text)

    if not all_chunks:
        print("No extractable text found in PDFs."); return

    print(f"Embedding {len(all_chunks)} chunks…")
    embs = model.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, embeddings=embs)
    with open(args.meta, "w", encoding="utf-8") as f:
        for m in metas: f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print("Saved embeddings ->", args.out)
    print("Saved metadata  ->", args.meta)
    print(f"Total chunks: {len(all_chunks)} across {len(pdfs)} PDFs")


if __name__ == "__main__":
    main()
