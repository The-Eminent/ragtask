# src/api/main.py
from __future__ import annotations

from typing import Dict, Any
from time import perf_counter
import os

from fastapi import FastAPI, Body
from elasticsearch import Elasticsearch

from ..retrieval.retriever import Retriever
from ..generation.generate import answer_question
from ..config import load_cfg

app = FastAPI()


def es_client(cfg):
    return Elasticsearch(
        cfg["elastic"]["url"],
        basic_auth=(cfg["elastic"]["username"], cfg["elastic"]["password"]),
        verify_certs=False,
        ssl_show_warn=False,
        request_timeout=300,        # was 60
        retry_on_timeout=True,
        max_retries=3,
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(payload: dict = Body(default={})):
    """
    Ingest local PDFs from cfg['data_dir'] (default ./data), chunk, and index.
    """
    # Lazy imports so startup never fails due to heavy deps
    from ..ingestion.pdf_loader import load_local_pdfs
    from ..ingestion.chunker import chunk_docs
    from ..indexing.indexer import index_chunks

    cfg = load_cfg()
    es = es_client(cfg)
    t0 = perf_counter()

    data_dir = cfg.get("data_dir", "./data")
    docs = load_local_pdfs(data_dir)
    t_load = perf_counter()

    if not docs:
        return {
            "documents": 0,
            "chunks": 0,
            "index_result": None,
            "error": f"No PDFs found in {data_dir}. Add at least one .pdf and retry.",
        }

    ch = chunk_docs(
        docs,
        method=cfg["chunk"]["method"],
        fallback_tokens=cfg["chunk"]["fallback_tokens"],
        overlap_tokens=cfg["chunk"]["overlap_tokens"],
    )
    t_chunk = perf_counter()

    res = index_chunks(es, cfg["index_name"], ch, cfg["elastic"]["dims"])
    t_index = perf_counter()

    return {
        "documents": len(docs),
        "chunks": len(ch),
        "index_result": res,
        "timings_ms": {
            "load": int((t_load - t0) * 1000),
            "chunk": int((t_chunk - t_load) * 1000),
            "index": int((t_index - t_chunk) * 1000),
            "total": int((t_index - t0) * 1000),
        },
    }


def _parse_file_ids_env() -> list[str] | None:
    """
    Parse file IDs from either GOOGLE_DRIVE_FILE_IDS or GDRIVE_FILE_IDS env vars.
    Comma-separated list -> list[str]
    """
    raw = os.getenv("GOOGLE_DRIVE_FILE_IDS") or os.getenv("GDRIVE_FILE_IDS")
    if not raw:
        return None
    return [s.strip() for s in raw.split(",") if s.strip()]


@app.post("/ingest/gdrive")
def ingest_gdrive(payload: Dict[str, Any] = Body(default={})):
    """
    Download PDFs from Google Drive and index them.

    JSON body examples (all fields optional thanks to env fallbacks):
      { "folder_id": "XXXXXXXXXXXX" }
      { "file_ids": ["FILE_ID_1", "FILE_ID_2"] }
      { "folder_id": "XXX", "file_ids": ["YYY"] }
      { "out_dir": "./data/gdrive" }

    Env fallbacks (any of these work):
      - GOOGLE_DRIVE_FOLDER_ID  (preferred)
      - GDRIVE_FOLDER_ID        (alias)
      - GOOGLE_DRIVE_FILE_IDS   (comma-separated)
      - GDRIVE_FILE_IDS         (alias)
    """
    # Lazy imports
    from ..ingestion.gdrive_loader import load_gdrive_pdfs
    from ..ingestion.chunker import chunk_docs
    from ..indexing.indexer import index_chunks

    cfg = load_cfg()
    es = es_client(cfg)

    # Prefer JSON body → fallback to env
    folder_id = (
        payload.get("folder_id")
        or os.getenv("GOOGLE_DRIVE_FOLDER_ID")
        or os.getenv("GDRIVE_FOLDER_ID")
    )

    file_ids = payload.get("file_ids")
    if file_ids is None:
        file_ids = _parse_file_ids_env()

    out_dir = payload.get("out_dir") or os.path.join(cfg.get("data_dir", "./data"), "gdrive")

    t0 = perf_counter()
    try:
        docs = load_gdrive_pdfs(folder_id=folder_id, file_ids=file_ids, out_dir=out_dir)
    except Exception as e:
        return {
            "downloaded": 0,
            "documents": 0,
            "chunks": 0,
            "index_result": None,
            "error": f"Drive download failed: {e}",
        }
    t_load = perf_counter()

    if not docs:
        return {
            "downloaded": 0,
            "documents": 0,
            "chunks": 0,
            "index_result": None,
            "error": "No PDFs fetched from Google Drive. Ensure the folder/files are publicly accessible or shared.",
        }

    # Chunk with your existing params
    ch = chunk_docs(
        docs,
        method=cfg["chunk"]["method"],
        fallback_tokens=cfg["chunk"]["fallback_tokens"],
        overlap_tokens=cfg["chunk"]["overlap_tokens"],
    )
    t_chunk = perf_counter()

    # Index into current index (ideally your 'rag_chunks' alias → rag_chunks_v3)
    res = index_chunks(es, cfg["index_name"], ch, cfg["elastic"]["dims"])
    t_index = perf_counter()

    return {
        "downloaded": len(docs),
        "documents": len(docs),
        "chunks": len(ch),
        "index_result": res,
        "timings_ms": {
            "download": int((t_load - t0) * 1000),
            "chunk": int((t_chunk - t_load) * 1000),
            "index": int((t_index - t_chunk) * 1000),
            "total": int((t_index - t0) * 1000),
        },
    }


@app.post("/query")
def query(payload: Dict[str, Any] = Body(...)):
    """
    JSON body:
    {
      "question": "…",
      "mode": "hybrid" | "bm25" | "dense" | "elser",
      "k": 5,
      "debug": false
    }
    """
    cfg = load_cfg()
    es = es_client(cfg)

    question = (payload.get("question") or "").strip()
    mode = (payload.get("mode") or "hybrid").lower()
    k = int(payload.get("k") or 5)
    debug = bool(payload.get("debug") or False)

    if not question:
        return {"error": "Missing 'question'."}

    # Prefer alias if present; fallback to configured index name.
    index_name = cfg.get("index_name") or "rag_chunks"

    # Build retriever with per-channel k = final k (simple & predictable)
    rrf_k = int(cfg.get("retrieval", {}).get("rrf_k", 60))
    retr = Retriever(
        es=es,
        index=index_name,
        per_channel_k=k,
        final_top_k=k,
        rrf_k=rrf_k,
    )

    t0 = perf_counter()

    hits = []
    counts = {"bm25": 0, "elser": 0, "dense": 0}
    debug_payload = None

    try:
        if mode == "bm25" and hasattr(retr, "bm25_only"):
            hits, counts = retr.bm25_only(question)
        elif mode == "dense" and hasattr(retr, "dense_only"):
            hits, counts = retr.dense_only(question)
        elif mode == "elser":
            hits, counts = retr.elser_only(question)
        else:  # hybrid
            if "return_debug" in retr.hybrid.__code__.co_varnames:
                hits, counts, debug_payload = retr.hybrid(question, return_debug=debug)
            else:
                hits, counts = retr.hybrid(question)
    except Exception as e:
        return {"error": str(e)}

    t_retrieve = perf_counter()

    # If debug is on, skip LLM to keep this endpoint snappy.
    if debug:
        return {
            "answer": None,
            "citations": [],
            "hits": hits,
            "retrieval": {"mode": mode, "counts": counts},
            "debug": debug_payload,
            "guardrails": {"status": "SKIPPED", "reason": "debug_mode"},
            "timings_ms": {
                "retrieve": int((t_retrieve - t0) * 1000),
                "generate": 0,
                "total": int((t_retrieve - t0) * 1000),
            },
        }

    # Otherwise, generate an answer with the LLM + guardrails
    t_gen_start = perf_counter()
    try:
        out = answer_question(question, hits, cfg.get("llm_model"))
        answer_text = out.get("answer")
        answer_citations = out.get("citations", [])
        guardrails = out.get("guardrails", {})
    except Exception as e:
        answer_text = f"[LLM error] {e}"
        answer_citations = []
        guardrails = {"status": "ABSTAIN", "reason": "llm_error"}
    t_end = perf_counter()

    return {
        "answer": answer_text,
        "citations": answer_citations,
        "hits": hits,  # included so the UI can always show "Top hits" even when not in debug
        "retrieval": {"mode": mode, "counts": counts},
        "guardrails": guardrails,
        "timings_ms": {
            "retrieve": int((t_retrieve - t0) * 1000),
            "generate": int((t_end - t_gen_start) * 1000),
            "total": int((t_end - t0) * 1000),
        },
    }
