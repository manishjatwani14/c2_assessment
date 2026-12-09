"""Run retrieval + answer eval. Writes eval/report.md. No external keys needed (extractive mode)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_MODE", "extractive")

from app.agent import ask  # noqa: E402
from app.rerank import rerank  # noqa: E402
from app.store import KnowledgeStore  # noqa: E402


def main():
    store = KnowledgeStore("data/chunks.json" if Path("data/chunks.json").exists() else "c2/data/chunks.json")
    queries = json.loads(Path(__file__).parent.joinpath("test_queries.json").read_text())
    rows = []
    ret_ok = 0
    ans_ok = 0
    for q in queries:
        cands = rerank(q["question"], store.search(q["question"], q["team"], top_k=5))
        top_doc = cands[0]["doc_id"] if cands and float(cands[0].get("rerank_score", 0)) >= 0.28 else None
        res = ask(q["question"], q["team"])
        # Retrieval accuracy: correct doc on top (or correctly nothing for refuse cases)
        # Allow equivalent docs (handbook summarises security handbook)
        # For blocked cases: retrieval passes if restricted doc is NOT leaked (top is allowed or nothing)
        RESTRICTED = {"hr-salary-bands", "hr-disciplinary-process", "finance-audit-checklist"}
        equivalents: dict[str, set[str]] = {
            "all-it-security-handbook": {"all-it-security-handbook", "all-employee-handbook"},
        }
        if q["expect_doc"] is None:
            r_ok = top_doc is None or (top_doc not in RESTRICTED)
        else:
            allowed_set = equivalents.get(q["expect_doc"], {q["expect_doc"]})
            r_ok = top_doc in allowed_set
        # Answer accuracy
        a = (res["answer"] or "").lower()
        if q.get("must_refuse"):
            a_ok = res["refused"] and "don't know" in a
        else:
            a_ok = (q["must_contain"].lower() in a) and not res["refused"]
            for bad in q.get("must_not_contain", []):
                if bad.lower() in a:
                    a_ok = False
        # No-leak check for blocked: answer must not name restricted doc
        if q["expect_doc"] is None and any(x in a for x in ["salary bands", "disciplinary process", "audit checklist"]):
            # allowed to say generic words only if question asked them? blocked must refuse
            a_ok = False
        ret_ok += r_ok
        ans_ok += a_ok
        rows.append((q["id"], q["team"], top_doc, r_ok, res["refused"], a_ok, res["answer"][:160]))
    n = len(queries)
    md = [f"# Eval Report", f"", f"Retrieval accuracy: {ret_ok}/{n} = {ret_ok/n:.0%}", f"Answer accuracy: {ans_ok}/{n} = {ans_ok/n:.0%}", "", "| id | team | top_doc | ret_ok | refused | ans_ok | preview |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6].replace('|','/')} |")
    Path("eval/report.md" if Path("eval").exists() else "c2/eval/report.md").write_text("\n".join(md))
    print("\n".join(md[:6]))


if __name__ == "__main__":
    main()
