# src/indexing/indexer.py
from __future__ import annotations

from typing import List, Dict
from time import perf_counter

from elasticsearch import Elasticsearch, helpers

from ..models import Chunk


def index_chunks(es: Elasticsearch, index_name: str, chunks: List[Chunk], dims: int) -> Dict:
    """
    Index chunk documents into Elasticsearch.
    - Computes 384-d embeddings with FastEmbed (BAAI/bge-small-en-v1.5).
    - Writes in small bulk batches with generous timeouts + retries so ELSER
      can run in the ingest pipeline without the client timing out.
    """
    t0 = perf_counter()

    # nothing to do
    if not chunks:
        return {
            "indexed": 0,
            "errors": 0,
            "timings_ms": {
                "load_model": 0,
                "embed": 0,
                "bulk": 0,
                "total": int((perf_counter() - t0) * 1000),
            },
        }

    # Delay heavy import so the server can start even if deps are missing
    try:
        from fastembed import TextEmbedding
    except Exception as e:
        raise ImportError(
            "FastEmbed import failed. If you're on Apple Silicon, run: "
            "`pip install onnxruntime-silicon` and then retry."
        ) from e

    # Initialize the tiny embedding model (384-dim)
    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    t_model = perf_counter()

    texts = [c.text for c in chunks]
    embeddings = list(model.embed(texts))  # generator -> list
    t_embed = perf_counter()

    actions = []
    for c, vec in zip(chunks, embeddings):
        if len(vec) != dims:
            # simple safety check to catch config/model mismatch
            raise ValueError(
                f"Embedding dims {len(vec)} != config dims {dims}. "
                "Set EMBED_DIMS=384 in .env or update config.yaml."
            )
        doc = {
            "doc_id": c.doc_id,
            "chunk_id": c.chunk_id,
            "title": c.title,
            "url": c.url,
            "page_start": c.page_range[0],
            "page_end": c.page_range[1],
            "text": c.text,       # BM25; ELSER ingest pipeline expands this text to sparse tokens
            "dense_vector": vec,  # cosine KNN
        }
        actions.append(
            {
                "_op_type": "index",
                "_index": index_name,
                "_id": c.chunk_id,
                "_source": doc,
            }
        )

    # Use generous timeouts and smaller batches to avoid request timeouts while ELSER runs
    # in the ingest pipeline. Also enable retries with backoff.
    es_long = es.options(request_timeout=300)  # per-request override
    ok, errors = helpers.bulk(
        es_long,
        actions,
        chunk_size=100,          # smaller batch → quicker request/ingest cycles
        max_retries=3,
        initial_backoff=2,
        max_backoff=30,
        request_timeout=300,     # for clients that read this kwarg via helpers.bulk
        raise_on_error=False,    # collect errors instead of raising
    )
    t_bulk = perf_counter()

    # The helpers.bulk() returns a list of error items when raise_on_error=False.
    error_count = len(errors) if errors else 0
    # Trim large error payloads but surface a hint for debugging
    sample_errors = errors[:3] if error_count else []

    return {
        "indexed": ok,
        "errors": error_count,
        "sample_errors": sample_errors,
        "timings_ms": {
            "load_model": int((t_model - t0) * 1000),
            "embed": int((t_embed - t_model) * 1000),
            "bulk": int((t_bulk - t_embed) * 1000),
            "total": int((t_bulk - t0) * 1000),
        },
    }
