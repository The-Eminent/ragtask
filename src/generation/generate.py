# src/generation/generate.py
from __future__ import annotations

import os
import re
import textwrap
from typing import List, Dict, Any
import requests


def _system_prompt() -> str:
    # Be explicit: only emit the bare "I don't know." when there is ZERO usable context.
    return textwrap.dedent("""
    You are a concise, citation-first assistant for a RAG system.

    Ground rules:
    - Use ONLY the provided CONTEXT blocks.
    - If there is NO relevant information in the context, answer exactly: "I don't know."
    - If there is ANY relevant information, DO NOT start with "I don't know." — instead,
      answer briefly using what is known and include citations.
    - Keep answers short (3–6 sentences or bullets).
    - Cite evidence inline with bracketed numbers like [1], [2] that refer to the blocks.
    """).strip()


def _build_user_prompt(question: str, hits: List[Dict[str, Any]]) -> str:
    blocks = []
    # Include up to 5 context chunks with IDs [1..5]
    for i, h in enumerate(hits[:5], start=1):
        title = h.get("title") or "Untitled"
        url = h.get("url") or ""
        pages = ""
        if h.get("page_start") is not None and h.get("page_end") is not None:
            pages = f"(pages {h.get('page_start')}–{h.get('page_end')})"
        text = (h.get("text") or "").strip()
        blocks.append(textwrap.dedent(f"""
        [{i}] {title} {pages}
        {url}
        ---
        {text}
        """).strip())

    ctx = "\n\n".join(blocks) if blocks else "(no context)"

    return textwrap.dedent(f"""
    QUESTION:
    {question}

    CONTEXT:
    {ctx}

    INSTRUCTIONS:
    - Answer the QUESTION using only the CONTEXT.
    - Include inline citations [1], [2] that map to the blocks above.
    - If the context truly lacks the answer, respond exactly: "I don't know."
    """).strip()


def _format_citations(hits: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out = []
    for h in hits[:5]:
        snippet = (h.get("text") or "").replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220] + "…"
        out.append({
            "title": h.get("title") or "Untitled",
            "url": h.get("url") or "",
            "snippet": snippet,
        })
    return out


def _call_ollama(model: str, system: str, user: str, *, host: str, max_tokens: int, temperature: float) -> str:
    # Use Ollama chat API with stream=false for simpler parsing
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens
        },
        "stream": False
    }
    r = requests.post(f"{host}/api/chat", json=payload, timeout=120)
    r.raise_for_status()
    j = r.json()
    return (j.get("message") or {}).get("content", "").strip()


def _strip_leading_idk(text: str, has_context: bool) -> str:
    """
    If the model started with some variant of "I don't know" but we *do* have context,
    remove that leading clause even when it's glued to punctuation/brackets.
    """
    if not text or not has_context:
        return text

    s = text.lstrip()

    pat = re.compile(
        r"""^
        (?:i\s*don['’]t\s*know
          |i\s*do\s*not\s*know
          |i['’]?\s*m\s*not\s*sure
          |im\s*not\s*sure)
        \s*[.,;:–—-]*
        (?:\s+|(?=[\[\(0-9]))
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    m = pat.match(s)
    if m:
        rest = s[m.end():].strip()
        # If the "rest" is only citation tokens like "[1]"/"[1,2]" treat as empty.
        if re.fullmatch(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", rest):
            return ""
        return rest or ""
    return text


# ---------- rule 1: “which doc mentions … ?” ----------
_STOP = {
    "which", "what", "where", "when", "who", "whom", "whose",
    "is", "are", "about", "mention", "mentions", "mentioned",
    "doc", "docs", "document", "documents", "pdf", "pdfs",
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with",
    "business", "model", "models"
}

def _extract_targets_from_question(q: str) -> List[str]:
    ql = q.lower()
    # quoted phrases first
    phrases = [m for m in re.findall(r'"([^"]+)"|\'([^\']+)\'', q)]
    targets = [p[0] or p[1] for p in phrases if (p[0] or p[1]).strip()]
    # keyword fallback: keep tokens >=4 chars not in stop
    tokens = re.findall(r"[a-z0-9\-]+", ql)
    for t in tokens:
        if len(t) >= 4 and t not in _STOP:
            targets.append(t)
    # dedupe, preserve order
    seen, out = set(), []
    for t in targets:
        t = t.strip().lower()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:5]  # enough


def _rule_doc_mentions(question: str, hits: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    ql = question.lower()
    triggers = ("which doc", "which document", "which pdf", "which file", "mentions", "mention")
    if not any(t in ql for t in triggers):
        return None

    targets = _extract_targets_from_question(question)
    if not targets:
        return None

    scored: List[Dict[str, Any]] = []
    for i, h in enumerate(hits[:10], start=1):  # examine more than 5 to be safe
        text = (h.get("text") or "").lower()
        score = sum(text.count(t) for t in targets)
        if score > 0:
            h2 = dict(h)
            h2["_rb_score"] = score
            h2["_rb_idx"] = i  # aligns with [i] blocks in prompt
            scored.append(h2)

    if not scored:
        return None

    scored.sort(key=lambda x: (-x["_rb_score"], x["_rb_idx"]))
    top = scored[:3]

    focus = ", ".join(f"“{t}”" for t in targets[:2])
    names = ", ".join(f"{h.get('title') or 'Untitled'} [{h.get('_rb_idx')}]" for h in top)
    answer = f"{names} mention {focus}."
    cites = _format_citations(top)
    return {"answer": answer, "citations": cites}


# ---------- rule 2: “list websites …” (extract domains) ----------
_DOM_RE = re.compile(r"\b(?:https?://)?(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", re.IGNORECASE)

def _extract_domains(text: str) -> List[str]:
    domains: List[str] = []
    seen: set[str] = set()
    for m in _DOM_RE.finditer(text or ""):
        dom = m.group(1).lower().rstrip(").,;:]")
        if dom not in seen:
            seen.add(dom)
            domains.append(dom)
    return domains

def _rule_list_websites(question: str, hits: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    ql = question.lower()
    if not any(w in ql for w in ("website", "websites", "sites")):
        return None

    # Prefer hits whose title hints this is a list-of-websites doc; else scan top few.
    prefer = [h for h in hits if "website" in (h.get("title") or "").lower()]
    scan = prefer or hits

    domains: List[str] = []
    for h in scan[:5]:
        domains.extend(_extract_domains(h.get("text") or ""))

    # Unique, preserve order
    uniq: List[str] = []
    seen: set[str] = set()
    for d in domains:
        if d not in seen:
            seen.add(d)
            uniq.append(d)

    if not uniq:
        return None

    top7 = uniq[:7]
    lines = [f"{i}. {d}" for i, d in enumerate(top7, 1)]
    # Cite the first relevant block [1]
    answer = "\n".join(lines) + " [1]"
    cites = _format_citations(prefer or hits)
    return {"answer": answer, "citations": cites}


def answer_question(question: str, hits: List[Dict[str, Any]], llm_model: str | None = None) -> Dict[str, Any]:
    """
    Returns:
      {
        "answer": str,
        "citations": [{title, url, snippet}, ...]
      }
    """
    # No evidence → abstain
    if not hits:
        return {"answer": "I don't know.", "citations": []}

    # 1) Deterministic rules before calling the LLM
    rb = _rule_doc_mentions(question, hits)
    if rb is not None:
        return rb

    rb2 = _rule_list_websites(question, hits)
    if rb2 is not None:
        return rb2

    # 2) LLM fallback
    provider = (os.getenv("LLM_PROVIDER") or "ollama").lower()
    model = llm_model or os.getenv("LLM_MODEL") or "qwen2.5:3b-instruct-q4_K_M"
    max_tokens = int(os.getenv("LLM_MAX_TOKENS") or 256)
    temperature = float(os.getenv("LLM_TEMPERATURE") or 0.2)
    host = os.getenv("OLLAMA_HOST") or "http://localhost:11434"

    system = _system_prompt()
    user = _build_user_prompt(question, hits)

    try:
        if provider == "ollama":
            text = _call_ollama(model, system, user, host=host, max_tokens=max_tokens, temperature=temperature)
        else:
            text = _call_ollama(model, system, user, host=host, max_tokens=max_tokens, temperature=temperature)

        # Trim any conservative "I don't know" preface
        text = _strip_leading_idk(text, has_context=bool(hits))

        # If nothing substantive left, abstain
        if not text:
            return {"answer": "I don't know.", "citations": []}

        # If the answer *starts* with "I don't know", suppress citations entirely
        if text.strip().lower().startswith(("i don't know", "i dont know", "i do not know")):
            return {"answer": "I don't know.", "citations": []}

        return {
            "answer": text,
            "citations": _format_citations(hits),
        }
    except Exception as e:
        return {
            "answer": f"[LLM error] {e}",
            "citations": _format_citations(hits),
        }
