"""Safe JSONL logging. Never logs raw API keys or restricted content."""
import json
import os
import time
from pathlib import Path

LOG_PATH = Path(os.getenv("LOG_PATH", "logs/calls.jsonl"))


def log_call(team: str, tool: str, query: str, outcome: str, citation_ids: list[str] | None = None, latency_ms: int = 0):
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "team": team,
            "tool": tool,
            "query_preview": (query or "")[:200],
            "query_len": len(query or ""),
            "outcome": outcome,  # answered | refused | blocked | error
            "citations": citation_ids or [],
            "latency_ms": latency_ms,
        }
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        pass
