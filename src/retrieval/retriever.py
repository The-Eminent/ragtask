# src/retrieval/retriever.py
from __future__ import annotations

from typing import List, Dict, Any, Tuple, Optional
from elasticsearch import Elasticsearch
from elasticsearch import ApiError
from fastembed import TextEmbedding


def _source_fields() -> List[str]:
    return ["doc_id", "chunk_id", "title", "url", "page_start", "page_end", "text"]


def _bm25_query(q: str, size: int) -> Dict[str, Any]:
    return {
        "size": size,
        "_source": _source_fields(),
        "query": {"match": {"text": {"query": q}}},
    }


def _elser_query(q: str, size: int) -> Dict[str, Any]:
    # query-time text_expansion against rank_features produced by ELSER
    return {
        "size": size,
        "_source": _source_fields(),
        "query": {
            "text_expansion": {
                "elser_embedding": {"model_id": ".elser_model_2", "model_text": q}
            }
        },
    }


def _dense_query(vec: List[float], size: int) -> Dict[str, Any]:
    # Native kNN search over indexed dense_vector (cosine)
    return {
        "size": size,
        "_source": _source_fields(),
        "knn": {
            "field": "dense_vector",
            "query_vector": vec,
            "k": size,
            "num_candidates": max(50, size * 5),
        },
    }


def _hits_to_list(h: Dict[str, Any], channel: Optional[str] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in h.get("hits", {}).get("hits", []):
        src = item.get("_source", {})
        rec = {
            "id": src.get("chunk_id"),
            "score": item.get("_score", 0.0),
            "doc_id": src.get("doc_id"),
            "title": src.get("title"),
            "url": src.get("url"),
            "page_start": src.get("page_start"),
            "page_end": src.get("page_end"),
            "text": src.get("text", ""),
        }
        if channel:
            rec["channel"] = channel
        out.append(rec)
    return out


def rrf_fuse(
    lists: List[List[Dict[str, Any]]], rrf_k: int, final_top_k: int
) -> List[Dict[str, Any]]:
    # Reciprocal Rank Fusion: score += 1 / (k + rank)
    scores: Dict[str, float] = {}
    best_meta: Dict[str, Dict[str, Any]] = {}
    for results in lists:
        for rank, item in enumerate(results, start=1):
            cid = item["id"]
            if cid is None:
                # Robustness: skip if a chunk somehow lacks an id
                cid = f"_row_{len(scores)}"
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in best_meta:
                best_meta[cid] = {k: v for k, v in item.items() if k != "channel"}
    fused = [{"id": cid, "rrf_score": sc, **best_meta[cid]} for cid, sc in scores.items()]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused[:final_top_k]


class Retriever:
    def __init__(
        self, es: Elasticsearch, index: str, per_channel_k: int, final_top_k: int, rrf_k: int
    ):
        self.es = es
        self.index = index
        self.per_k = per_channel_k
        self.final_k = final_top_k
        self.rrf_k = rrf_k
        self._emb: TextEmbedding | None = None

    def _embedder(self) -> TextEmbedding:
        if self._emb is None:
            # small + fast on CPU
            self._emb = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return self._emb

    def _try_elser(self, q: str) -> Tuple[List[Dict[str, Any]], bool]:
        """Returns (hits, elser_ok). If ELSER isn't deployed/ready, returns ([], False)."""
        try:
            res = self.es.search(index=self.index, body=_elser_query(q, self.per_k))
            return _hits_to_list(res, channel="elser"), True
        except ApiError as e:
            if getattr(e, "status", None) in (400, 404):
                return [], False
            return [], False
        except Exception:
            return [], False

    # ---- single-channel helpers ----

    def bm25_only(self, q: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        bm = self.es.search(index=self.index, body=_bm25_query(q, self.per_k))
        bm_l = _hits_to_list(bm, channel="bm25")
        return bm_l[: self.final_k], {"bm25": len(bm_l), "elser": 0, "dense": 0}

    def dense_only(self, q: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        vec = list(self._embedder().embed([q]))[0]
        dn = self.es.search(index=self.index, body=_dense_query(vec, self.per_k))
        dn_l = _hits_to_list(dn, channel="dense")
        return dn_l[: self.final_k], {"bm25": 0, "elser": 0, "dense": len(dn_l)}

    def elser_only(self, q: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        el_hits, _ok = self._try_elser(q)
        return el_hits[: self.final_k], {"bm25": 0, "elser": len(el_hits), "dense": 0}

    # ---- hybrid ----

    def hybrid(
        self, q: str, return_debug: bool = False
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int], Optional[Dict[str, Any]]]:
        bm = self.es.search(index=self.index, body=_bm25_query(q, self.per_k))
        bm_l = _hits_to_list(bm, channel="bm25")

        el_l, _ok = self._try_elser(q)

        vec = list(self._embedder().embed([q]))[0]
        dn = self.es.search(index=self.index, body=_dense_query(vec, self.per_k))
        dn_l = _hits_to_list(dn, channel="dense")

        fused = rrf_fuse([bm_l, el_l, dn_l], self.rrf_k, self.final_k)
        counts = {"bm25": len(bm_l), "elser": len(el_l), "dense": len(dn_l)}
        debug = {"bm25": bm_l, "elser": el_l, "dense": dn_l} if return_debug else None
        return fused, counts, debug
