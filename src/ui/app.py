# ui/app.py
from __future__ import annotations

import os
import re
import textwrap
import time
from typing import Any, Dict, List

import requests
import streamlit as st


API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Demo", page_icon="🧠", layout="wide")
st.title("🧠 RAG Demo")

with st.sidebar:
    st.subheader("⚙️ Settings")
    api_base = st.text_input("API base", API_BASE)
    mode = st.selectbox("Retrieval mode", ["hybrid", "bm25", "elser", "dense"], index=0)
    k = st.slider("Top-K", min_value=1, max_value=10, value=5, step=1)
    debug = st.toggle("Debug (retrieval only — skip LLM)", value=False)
    st.caption("Tip: set API_BASE env var to override default.")

question = st.text_area("Ask a question about your PDFs", placeholder="e.g., What are these PDFs about?")
go = st.button("Ask", type="primary", use_container_width=True)


def _flatten_answer(resp: Dict[str, Any]) -> str:
    """
    Handle both shapes:
      - {"answer": "text", ...}
      - {"answer": {"answer": "text", "citations":[...]}, ...}
      - older: {"text": "..."} (graceful fallback)
    """
    ans = resp.get("answer")
    if isinstance(ans, str):
        return ans
    if isinstance(ans, dict):
        return ans.get("answer") or ans.get("text") or "I don't know."
    # super old shape
    return resp.get("text") or "I don't know."


def _collect_cites(resp: Dict[str, Any]) -> List[Dict[str, str]]:
    # Prefer top-level citations; else look inside answer dict
    cites = resp.get("citations")
    if isinstance(cites, list):
        return cites
    ans = resp.get("answer")
    if isinstance(ans, dict) and isinstance(ans.get("citations"), list):
        return ans["citations"]
    return []


def _format_hit(h: Dict[str, Any]) -> str:
    title = h.get("title") or "Untitled"
    url = h.get("url") or ""
    score = h.get("score") or h.get("rrf_score") or 0
    text = (h.get("text") or "").replace("\n", " ")
    snippet = textwrap.shorten(text, width=360, placeholder="…")
    pages = ""
    if h.get("page_start") is not None and h.get("page_end") is not None:
        pages = f" · pages {h.get('page_start')}–{h.get('page_end')}"
    link = f"  \n[{url}]({url})" if url else ""
    return f"**{title}** (score: {score:.3f}){pages}{link}\n\n> {snippet}"


def _is_abstain(text: str) -> bool:
    if not text:
        return True
    norm = text.strip().lower().rstrip(".")
    return norm in {"i don't know", "i dont know", "unknown"}


def _extract_refs(answer_text: str) -> List[int]:
    return [int(m) for m in re.findall(r"\[(\d+)\]", answer_text or "")]


if go:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        payload = {"question": question.strip(), "mode": mode, "k": k, "debug": debug}
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{api_base}/query", json=payload, timeout=120)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

        # Timings
        tms = data.get("timings_ms") or {}
        colA, colB, colC = st.columns(3)
        colA.metric("Retrieve (ms)", tms.get("retrieve", "-"))
        colB.metric("Generate (ms)", tms.get("generate", "-"))
        colC.metric("Total (ms)", tms.get("total", int((time.perf_counter() - t0) * 1000)))

        answer_raw = data.get("answer")

        # Debug mode: show banner and skip answer/citations
        if debug or answer_raw is None:
            st.info("**Debug mode** is ON - generation skipped. Showing retrieval only.")
        else:
            # Answer
            answer_text = _flatten_answer(data)
            st.subheader("💡 Answer")
            st.write(answer_text)

            # Only show citations when the model actually answered (not abstained)
            if not _is_abstain(answer_text):
                cites = _collect_cites(data)
                if cites:
                    # Optional: emphasize only the cited refs if present in text
                    refs = _extract_refs(answer_text)
                    if refs:
                        # Keep the cited order if possible
                        dedup = []
                        seen = set()
                        for i in refs:
                            if i not in seen and 1 <= i <= len(cites):
                                seen.add(i)
                                dedup.append(cites[i - 1])
                        cites = dedup or cites

                    st.subheader("📎 Citations")
                    for i, c in enumerate(cites, start=1):
                        title = c.get("title") or "Untitled"
                        url = c.get("url") or ""
                        snippet = (c.get("snippet") or "").replace("\n", " ")
                        st.markdown(f"**[{i}] {title}**")
                        if url:
                            st.caption(url)
                        if snippet:
                            st.write(snippet)
            else:
                # If abstaining, explicitly avoid showing any citations
                pass

        # Retrieval diagnostics (always useful)
        with st.expander("Retrieval details"):
            counts = (data.get("retrieval") or {}).get("counts") or {}
            st.json({"mode": mode, "k": k, "counts": counts})

            # Raw fused hits
            hits = data.get("hits") or []
            if hits:
                st.markdown("**Top hits**")
                for h in hits:
                    st.markdown(_format_hit(h))
                    st.divider()

            # Channel-specific debug payload (if backend returned it)
            dbg = data.get("debug") or {}
            for channel in ("bm25", "elser", "dense"):
                arr = dbg.get(channel)
                if isinstance(arr, list) and arr:
                    st.markdown(f"**{channel.upper()} hits**")
                    for h in arr:
                        st.markdown(_format_hit(h))
                        st.caption(f"channel={h.get('channel')} • id={h.get('id')} • score={h.get('score')}")
                        st.divider()
