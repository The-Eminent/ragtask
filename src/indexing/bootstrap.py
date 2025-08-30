# src/indexing/bootstrap.py
from __future__ import annotations

import sys
import time
from elasticsearch import Elasticsearch
from ..config import load_cfg


def es_client(cfg) -> Elasticsearch:
    es = Elasticsearch(
        cfg["elastic"]["url"],                             # e.g. https://localhost:9200
        basic_auth=(cfg["elastic"]["username"], cfg["elastic"]["password"]),
        verify_certs=False,                                # local self-signed cert
        ssl_show_warn=False,                               # silence warnings
        request_timeout=60,
    )
    info = es.info()
    print(f"Connected to ES {info['version']['number']} (cluster: {info['cluster_name']})")
    return es


def deploy_elser(es: Elasticsearch, model_id: str = ".elser_model_2"):
    """Deploy ELSER v2 on ES 8.14.x using the legacy _deploy endpoint."""
    print("Ensuring ELSER v2 is deployed…")
    try:
        es.transport.perform_request("POST", f"/_ml/trained_models/{model_id}/_deploy")
        time.sleep(1.5)  # small grace period
        print("ELSER deployment requested via /_deploy")
    except Exception as e:
        msg = str(e).lower()
        if "already" in msg or "409" in msg:
            print("ELSER already deployed — continuing.")
        else:
            raise


def create_ingest_pipeline(es: Elasticsearch, pipeline_id: str, model_id: str):
    """
    Ingest pipeline: expand 'text' using ELSER (text_expansion) into 'elser_embedding'.
    NOTE:
      - field_map maps SOURCE -> MODEL INPUT (our 'text' -> 'text_field')
      - results field must be mapped as rank_features in the index
      - on_failure captures inference errors and keeps indexing flowing
    """
    body = {
        "description": "ELSER v2 sparse expansion of 'text' into 'elser_embedding'",
        "processors": [
            {
                "inference": {
                    "model_id": model_id,
                    "inference_config": {
                        "text_expansion": {"results_field": "elser_embedding"}
                    },
                    # CORRECT direction: source doc field -> model input name
                    "field_map": {"text": "text_field"},
                }
            }
        ],
        "on_failure": [
            {
                "set": {
                    "field": "elser_error",
                    "value": "{{ _ingest.on_failure_message }}"
                }
            }
        ],
    }
    es.ingest.put_pipeline(id=pipeline_id, body=body)
    print(f"Created/updated ingest pipeline: {pipeline_id}")


def create_index(es: Elasticsearch, index: str, dims: int, pipeline_id: str):
    """
    Create index:
      - text (BM25)
      - elser_embedding (rank_features) for ELSER tokens
      - dense_vector (cosine, indexed)
      Default pipeline triggers ELSER at index-time.
    """
    if es.indices.exists(index=index):
        print(f"Index '{index}' already exists — skipping create.")
        return

    body = {
        "settings": {"index": {"default_pipeline": pipeline_id}},
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "title": {"type": "keyword"},
                "url": {"type": "keyword"},
                "page_start": {"type": "integer"},
                "page_end": {"type": "integer"},
                "text": {"type": "text"},                     # BM25
                "elser_embedding": {"type": "rank_features"}, # ELSER tokens
                "dense_vector": {                             # cosine KNN
                    "type": "dense_vector",
                    "dims": dims,
                    "index": True,
                    "similarity": "cosine",
                },
            }
        },
    }
    es.indices.create(index=index, body=body)
    print(f"Created index: {index}")


def main():
    cfg = load_cfg()
    es = es_client(cfg)

    # 1) Deploy ELSER (v2)
    deploy_elser(es, model_id=".elser_model_2")

    # 2) Create/update ingest pipeline
    pipeline_id = "elser_v2_ingest"
    create_ingest_pipeline(es, pipeline_id=pipeline_id, model_id=".elser_model_2")

    # 3) Create index with default pipeline (no-op if exists)
    create_index(
        es,
        index=cfg["index_name"],
        dims=cfg["elastic"]["dims"],
        pipeline_id=pipeline_id,
    )
    print("✅ Bootstrap complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Bootstrap failed: {e}", file=sys.stderr)
        sys.exit(1)
