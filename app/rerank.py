"""Second-stage rerank: vector score + keyword overlap bonus."""
import re

_WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    # Lightweight stem so acknowledge/acknowledged/acknowledges match
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s"):
        w = w[:-1]
    if len(w) > 5 and w.endswith("e"):
        w = w[:-1]
    return w


def _tokens(s: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall((s or "").lower()) if len(w) > 1}


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    qtok = _tokens(query)
    out = []
    for c in candidates:
        ctok = _tokens(f"{c.get('section','')} {c.get('text','')}")
        overlap = len(qtok & ctok) / max(1, len(qtok))
        combined = 0.7 * float(c.get("score", 0)) + 0.3 * overlap
        out.append({**c, "rerank_score": combined, "overlap": overlap})
    out.sort(key=lambda d: d["rerank_score"], reverse=True)
    return out
