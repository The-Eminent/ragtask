# src/safety/guardrails.py
from __future__ import annotations
from typing import Dict, Any, List

MAX_QUESTION_LEN = 500  # simple sanity cap

def sanitize_question(q: str) -> str:
    """Trim whitespace and cap maximum length to avoid junk / abuse."""
    return (q or "").strip()[:MAX_QUESTION_LEN]

def weak_evidence(hits: List[Dict[str, Any]], counts: Dict[str, int]) -> bool:
    """
    Heuristic to decide if we should abstain even when we have *some* hit:
    - No hits at all     -> weak
    - Only one retrieval channel and one hit -> weak
    - Very short top hit text (likely noise) -> weak
    """
    if not hits:
        return True

    total_channels = sum(1 for n in ("bm25", "elser", "dense") if counts.get(n, 0) > 0)
    if total_channels <= 1 and len(hits) <= 1:
        return True

    top_text = (hits[0].get("text") or "").strip()
    if len(top_text) < 40:
        return True

    return False
