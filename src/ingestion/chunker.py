# src/ingestion/chunker.py
from __future__ import annotations
from typing import List, Tuple
import re
import tiktoken
from src.models import Document, Chunk

def _tokenizer():
    # simple, fast token counter
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        # fallback: approximate tokens as words
        class Fallback:
            def encode(self, s): return s.split()
        return Fallback()

def _split_headings(text: str) -> List[str]:
    """
    Light heading-aware split: split on big/uppercase lines or numbered headings.
    Fallback to paragraphs if no headings detected.
    """
    lines = text.splitlines()
    blocks, buf = [], []
    heading_re = re.compile(r"^\s*(?:[A-Z][A-Z0-9 ._-]{6,}|[0-9]{1,2}\.|[IVX]{1,4}\.)")
    for ln in lines:
        if heading_re.match(ln.strip()) and buf:
            blocks.append("\n".join(buf).strip())
            buf = [ln]
        else:
            buf.append(ln)
    if buf:
        blocks.append("\n".join(buf).strip())
    # if everything tiny, just return paragraphs
    if sum(len(b) > 200 for b in blocks) < 2:
        blocks = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    return blocks

def chunk_docs(docs: List[Document], method: str = "heading_aware",
               fallback_tokens: int = 300, overlap_tokens: int = 75) -> List[Chunk]:
    enc = _tokenizer()
    chunks: List[Chunk] = []

    for d in docs:
        blocks = _split_headings(d.text) if method == "heading_aware" else [d.text]
        # naive page estimation: we can't track exact page ranges after text merge,
        # so treat page range as (1, pages) for now. We'll refine later if needed.
        page_range: Tuple[int, int] = (1, d.pages)

        buf_tokens = 0
        buf_texts: List[str] = []
        chunk_idx = 0

        def flush():
            nonlocal buf_texts, buf_tokens, chunk_idx
            if not buf_texts: return
            text = "\n".join(buf_texts).strip()
            chunk_id = f"{d.doc_id}-{chunk_idx:04d}"
            chunks.append(Chunk(
                chunk_id=chunk_id,
                doc_id=d.doc_id,
                title=d.title,
                url=d.url,
                page_range=page_range,
                text=text
            ))
            chunk_idx += 1
            buf_texts, buf_tokens = [], 0

        for block in blocks:
            toks = enc.encode(block)
            if len(toks) <= fallback_tokens - buf_tokens:
                buf_texts.append(block)
                buf_tokens += len(toks)
            else:
                # window the block into ~fallback_tokens with overlap
                start = 0
                while start < len(toks):
                    end = start + (fallback_tokens - buf_tokens)
                    piece_toks = toks[start:end]
                    piece = block if piece_toks is toks else block  # cheap path; encode only for counts
                    # re-encode piece to text conservatively
                    piece = block[start:end] if hasattr(enc, "decode") else block
                    buf_texts.append(block if piece.strip() == "" else piece)
                    buf_tokens = fallback_tokens
                    flush()
                    # overlap
                    start = max(start + (fallback_tokens - overlap_tokens), end)

        flush()
    return chunks
