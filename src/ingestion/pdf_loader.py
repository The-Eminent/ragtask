# src/ingestion/pdf_loader.py
from __future__ import annotations
from pathlib import Path
import hashlib
import fitz  # PyMuPDF
from typing import List
from src.models import Document

def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

def load_local_pdfs(data_dir: str = "data") -> List[Document]:
    """
    Load PDFs from a local folder. Each Document holds full text and page count.
    """
    docs: List[Document] = []
    p = Path(data_dir)
    if not p.exists():
        return docs

    for pdf_path in sorted(p.glob("*.pdf")):
        with fitz.open(pdf_path) as doc:
            texts = []
            for page in doc:
                texts.append(page.get_text("text"))
            full_text = "\n".join(texts)
            title = pdf_path.stem
            url = pdf_path.resolve().as_uri()
            doc_id = _hash(str(pdf_path.resolve()))
            docs.append(Document(doc_id=doc_id, title=title, url=url, pages=len(doc), text=full_text))
    return docs
