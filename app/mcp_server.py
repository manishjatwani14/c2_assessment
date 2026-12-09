"""MCP server with 3 tools. Team comes from MCP_API_KEY env, never from tool args."""
import os
import time

try:
    from mcp.server.fastmcp import FastMCP  # mcp<2
except ImportError:  # mcp>=2 renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

from .agent import _is_blocked_topic
from .auth import get_team
from .logging_utils import log_call
from .store import KnowledgeStore

mcp = FastMCP("c2-assistant")


def _ctx_team() -> str:
    team = get_team(os.getenv("MCP_API_KEY"))
    if not team:
        raise ValueError("Invalid MCP_API_KEY")
    return team


def _store() -> KnowledgeStore:
    from pathlib import Path

    for p in ("data/chunks.json", "c2/data/chunks.json"):
        if Path(p).exists():
            return KnowledgeStore(p)
    here = Path(__file__).resolve()
    return KnowledgeStore(here.parent.parent / "data" / "chunks.json")


@mcp.tool()
def search_knowledge(query: str) -> dict:
    """Search allowed knowledge. Team is taken from server API key, not from query."""
    t0 = time.time()
    team = _ctx_team()
    if _is_blocked_topic(query, team):
        log_call(team, "search_knowledge", query, "refused", [], int((time.time() - t0) * 1000))
        return {"answer": "I don't know.", "citations": []}
    store = _store()
    from .rerank import rerank

    cands = rerank(query, store.search(query, team, top_k=5))
    if not cands or float(cands[0].get("rerank_score", 0)) < 0.28:
        log_call(team, "search_knowledge", query, "refused", [], int((time.time() - t0) * 1000))
        return {"answer": "I don't know.", "citations": []}
    out = [
        {"doc_id": c["doc_id"], "section": c["section"], "version": c.get("version", ""), "snippet": c["text"][:600]}
        for c in cands[:3]
    ]
    log_call(team, "search_knowledge", query, "answered", [c["doc_id"] for c in out], int((time.time() - t0) * 1000))
    return {"results": out}


@mcp.tool()
def get_document_section(doc_id: str, section: str) -> dict:
    """Fetch one section. Returns generic not-found for blocked or missing (no existence leak)."""
    team = _ctx_team()
    store = _store()
    c = store.get_section(doc_id, section, team)
    log_call(team, "get_document_section", f"{doc_id}#{section}", "answered" if c else "refused", [doc_id] if c else [])
    if not c:
        return {"answer": "I don't know."}
    return {"doc_id": c["doc_id"], "section": c["section"], "version": c.get("version", ""), "text": c["text"][:2000]}


@mcp.tool()
def list_sources() -> dict:
    """List only sources this team may see."""
    team = _ctx_team()
    store = _store()
    srcs = store.list_sources(team)
    log_call(team, "list_sources", "", "answered", [s["doc_id"] for s in srcs])
    return {"team": team, "sources": srcs}


if __name__ == "__main__":
    mcp.run()
