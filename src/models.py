# src/models.py
from __future__ import annotations
from pydantic import BaseModel
from typing import Literal, Tuple, List

class Document(BaseModel):
    doc_id: str
    title: str
    url: str
    pages: int
    text: str

class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    url: str
    page_range: Tuple[int, int]
    text: str

class Hit(BaseModel):
    chunk_id: str
    score: float
    channel: Literal["bm25", "elser", "dense"]

class Citation(BaseModel):
    title: str
    url: str
    snippet: str

class Answer(BaseModel):
    text: str
    citations: List[Citation]
