"""FastAPI: POST /ask with API-key auth."""
import time

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from .agent import ask
from .auth import get_team
from .logging_utils import log_call
from .store import KnowledgeStore

app = FastAPI(title="Secure Knowledge Assistant")


class AskReq(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/sources")
def sources(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    team = get_team(x_api_key)
    if not team:
        raise HTTPException(status_code=401, detail="Invalid API key")
    store = KnowledgeStore(_chunks_path())
    return {"team": team, "sources": store.list_sources(team)}


@app.post("/ask")
def ask_post(body: AskReq, x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    t0 = time.time()
    team = get_team(x_api_key)
    if not team:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if not body.question or not body.question.strip():
        raise HTTPException(status_code=400, detail="question required")
    result = ask(body.question.strip(), team)
    outcome = "refused" if result["refused"] else "answered"
    log_call(
        team=team,
        tool="/ask",
        query=body.question,
        outcome=outcome,
        citation_ids=[c["doc_id"] for c in result["citations"]],
        latency_ms=int((time.time() - t0) * 1000),
    )
    return {"team": team, **result}


def _chunks_path() -> str:
    from pathlib import Path

    for p in ("data/chunks.json", "c2/data/chunks.json"):
        if Path(p).exists():
            return p
    here = Path(__file__).resolve()
    cand = here.parent.parent / "data" / "chunks.json"
    return str(cand)
