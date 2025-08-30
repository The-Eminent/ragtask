# src/config.py
from __future__ import annotations
import os
from pathlib import Path
import yaml

try:
    from dotenv import load_dotenv
except Exception:
    # dotenv is optional; if missing we'll just use process env + yaml
    def load_dotenv(*args, **kwargs):
        return None


def _to_bool(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


def load_cfg() -> dict:
    """
    Loads config in this precedence:
      1) .env (if present)
      2) config.yaml (if present)
      3) sensible defaults
    Returns a flat+nested dict that all modules use.
    """
    # Load .env if available
    load_dotenv(override=True)

    root = Path(__file__).resolve().parents[1]
    yaml_path = root / "config.yaml"
    base = {}
    if yaml_path.exists():
        with open(yaml_path, "r") as f:
            base = yaml.safe_load(f) or {}

    # Helpers to read from env OR from yaml OR default
    def _env(key: str, default=None):
        return os.getenv(key, default)

    elastic_base = base.get("elastic", {})

    cfg = {
        "index_name": _env("INDEX_NAME", base.get("index_name", "rag_chunks_v1")),
        "data_dir": _env("DATA_DIR", base.get("data_dir", "./data")),
        "elastic": {
            "url": _env("ELASTIC_URL", elastic_base.get("url", "https://localhost:9200")),
            "username": _env("ELASTIC_USERNAME", elastic_base.get("username", "elastic")),
            "password": _env("ELASTIC_PASSWORD", elastic_base.get("password", "")),
            "dims": int(_env("EMBED_DIMS", elastic_base.get("dims", 384))),
        },
        "chunk": {
            "method": _env("CHUNK_METHOD", base.get("chunk", {}).get("method", "heading_aware")),
            "fallback_tokens": int(_env("CHUNK_TOKENS", base.get("chunk", {}).get("fallback_tokens", 300))),
            "overlap_tokens": int(_env("CHUNK_OVERLAP", base.get("chunk", {}).get("overlap_tokens", 75))),
        },
        "retrieval": {
            "mode": _env("RETRIEVAL_MODE", base.get("retrieval", {}).get("mode", "hybrid")),
            "per_channel_k": int(_env("RETRIEVAL_PER_CHANNEL_K", base.get("retrieval", {}).get("per_channel_k", 20))),
            "final_top_k": int(_env("RETRIEVAL_FINAL_TOP_K", base.get("retrieval", {}).get("final_top_k", 5))),
            "rrf_k": int(_env("RETRIEVAL_RRF_K", base.get("retrieval", {}).get("rrf_k", 60))),
            "use_reranker": _to_bool(_env("RETRIEVAL_USE_RERANKER", base.get("retrieval", {}).get("use_reranker", False))),
        },
        # <-- the key your API expects:
        "llm_model": _env("LLM_MODEL", base.get("llm_model", "phi3:mini")),
    }
    return cfg
