"""Team-filtered TF-IDF retrieval (lightweight embeddings stand-in).

Server-side access control happens HERE, before scoring:
  - filter chunks to allowed_teams(team)
  - exclude status containing 'superseded'
Production swap: replace TfidfVectorizer with sentence-transformers
without changing the filter logic.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .auth import allowed_teams


class KnowledgeStore:
    def __init__(self, chunks_path: str | Path = "data/chunks.json"):
        self.chunks_path = Path(chunks_path)
        self.chunks: list[dict] = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])

    def _allowed_indices(self, team: str) -> list[int]:
        allowed = allowed_teams(team)
        idx = []
        for i, c in enumerate(self.chunks):
            if c.get("team", "all") not in allowed:
                continue
            if "superseded" in (c.get("status", "") or "").lower():
                continue
            idx.append(i)
        return idx

    def search(self, query: str, team: str, top_k: int = 6) -> list[dict]:
        allowed_idx = self._allowed_indices(team)
        if not allowed_idx or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix[allowed_idx])[0]
        order = np.argsort(sims)[::-1][:top_k]
        results = []
        for rank in order:
            i = allowed_idx[int(rank)]
            c = self.chunks[i]
            results.append({**c, "score": float(sims[int(rank)])})
        return results

    def get_section(self, doc_id: str, section: str, team: str) -> dict | None:
        """Single-section fetch with same access control. Returns None for blocked/missing."""
        allowed = allowed_teams(team)
        for c in self.chunks:
            if c["doc_id"] != doc_id:
                continue
            if c.get("team", "all") not in allowed:
                return None
            if "superseded" in (c.get("status", "") or "").lower():
                return None
            if c["section"].lower() == section.lower():
                return {**c, "score": 1.0}
        return None

    def list_sources(self, team: str) -> list[dict]:
        allowed = allowed_teams(team)
        seen: dict[str, dict] = {}
        for c in self.chunks:
            if c.get("team", "all") not in allowed:
                continue
            if "superseded" in (c.get("status", "") or "").lower():
                continue
            if c["doc_id"] not in seen:
                seen[c["doc_id"]] = {
                    "doc_id": c["doc_id"],
                    "team": c["team"],
                    "version": c["version"],
                    "file": c["file"],
                }
        return sorted(seen.values(), key=lambda d: d["doc_id"])
