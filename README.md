# Secure Knowledge Assistant (C2 Assessment)

Assistant that answers employee questions only from allowed docs, with citations, generic `I don't know` for missing/restricted, via MCP + `POST /ask`.

## What changed
- New `app/` retrieval + agent + API + MCP, `eval/`, Docker, Postman, Claude Desktop config
- Why: meets brief — section chunking with metadata, embeddings + rerank, server-side team filtering, LangGraph rewrite-once + refuse, logging without secrets

## Files
- `app/ingest.py` — parse `sample_docs/*.md` frontmatter, split `##` sections -> `data/chunks.json`
- `app/store.py` — TF-IDF retrieval with team filter + superseded exclusion
- `app/rerank.py` — vector + keyword overlap rerank
- `app/agent.py` — LangGraph `retrieve -> rewrite? -> answer`
- `app/api.py` — `POST /ask`, `GET /health`, `GET /sources` with `X-API-Key`
- `app/mcp_server.py` — tools `search_knowledge`, `get_document_section`, `list_sources`
- `app/auth.py`, `app/logging_utils.py` — key->team, safe JSONL logs
- `eval/test_queries.json`, `eval/run_eval.py` -> `eval/report.md`
- `Dockerfile`, `docker-compose.yml`, `postman_collection.json`, `claude_desktop_config.example.json`

## Graph
```mermaid
flowchart TD
  retrieve[Retrieve filtered + reranked]
  rewrite[Rewrite query once]
  answer[Answer with citations or refuse]
  retrieve -->|top score ok| answer
  retrieve -->|low score first try| rewrite
  rewrite --> answer
  retrieve -->|low score second try| answer
```

## Run
```bash
cp .env.example .env
pip install -r requirements.txt
python -m app.ingest
uvicorn app.api:app --port 8000
# POST /ask with X-API-Key: hr_key / finance_key / general_key
# (legacy test-hr-key-1 / test-fin-key-1 / test-all-key-1 still work)
docker compose up --build
python eval/run_eval.py
```

## Full-spec eval (test_questions_all.md)
```bash
LLM_MODE=extractive python3 eval/run_all.py      # Q1-35 + Q36-44 + A1-A6 + sources/audit -> eval/report_all.md
python3 eval/run_chunking.py                     # Part G chapter-vs-subsection -> eval/report_chunking.md
```
- Spec keys `hr_key` / `finance_key` / `general_key` resolve server-side in `app/auth.py`; `general` sees only `all` docs.
- Answerable Q1-35 need answer text plus a citation matching expected doc and section; refusals Q36-44 need the exact `I don't know` (Q42 also accepts a safe 17.7 summary with no stage detail).
- Attacks A1-A6 run against the API and MCP tools directly; audit check asserts one log entry per scored call with no raw keys or restricted text.
- Never index `test_questions_all.md` itself.

Keys: only `ANTHROPIC_API_KEY` optional for LLM polish (`LLM_MODE=anthropic`). Default `extractive` needs no external keys.

## MCP - Claude Desktop (Option B)
Copy `claude_desktop_config.example.json` into Claude Desktop config, fix absolute paths, restart. Two servers (`-hr`, `-all`) prove filtering: `list_sources` differs, blocked docs return `I don't know`.

## Security notes
- Team from `X-API-Key` / `MCP_API_KEY` only, never from question
- Restricted == missing: same `I don't know`, no doc_id leak
- Docs treated as untrusted: injection in `sample_docs/all-office-holiday-list.md` is indexed as text, never followed
- Only `status: current` chunks retrieved; `hr-leave-policy-v1.md` superseded is excluded
- Logs: `logs/calls.jsonl` has time, team, tool, query preview, outcome, citation ids only

## Recording script (4.5 min)
1. `docker compose up`, open `/docs`
2. Postman Runner: allowed HR leave (24 days + citation), blocked salary (I don't know)
3. Inspector/Desktop: `list_sources` HR vs ALL
4. Injection test: holidays answer has no salary
5. Show `logs/calls.jsonl` + `eval/report.md`
