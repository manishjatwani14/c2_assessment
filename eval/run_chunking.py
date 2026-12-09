"""Part G chunking experiment: handbook as ## chapters (~450 words) vs
##+### subsections (~100 words). Runs Q15-35 on both indexes and records
hit@5 plus correct-subsection rate. Writes eval/report_chunking.md.

Usage: python3 eval/run_chunking.py   (run from repo root)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingest import ingest_dir  # noqa: E402
from app.store import KnowledgeStore  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CHAPTERS = REPO / "data" / "chunks_chapters.json"
SUBSECTIONS = REPO / "data" / "chunks_subsections.json"


def section_hit(chunks: list[dict], case: dict) -> bool:
    groups = case.get("expect_section_groups")
    if groups:
        subs = {s.lower() for g in groups for s in g}
    else:
        subs = {s.lower() for s in case.get("expect_sections", [])}
    docs = set(case.get("expect_docs", []))
    return any(
        c.get("doc_id") in docs and any(s in (c.get("section") or "").lower() for s in subs)
        for c in chunks
    )


def doc_hit(chunks: list[dict], case: dict) -> bool:
    docs = set(case.get("expect_docs", []))
    return any(c.get("doc_id") in docs for c in chunks)


def avg_handbook_words(chunks: list[dict]) -> float:
    hb = [c for c in chunks if c.get("doc_id") == "all-employee-handbook"]
    if not hb:
        return 0.0
    return sum(len(c["text"].split()) for c in hb) / len(hb)


def main() -> int:
    from app.auth import get_team

    cases = json.loads((REPO / "eval" / "cases_all.json").read_text())
    qs = [c for c in cases["answerable"] if 15 <= c["id"] <= 35]
    sample_dir = REPO / "sample_docs" if (REPO / "sample_docs").exists() else REPO / "c2" / "sample_docs"

    print("building chapter index ...")
    ingest_dir(sample_dir, CHAPTERS, level="chapters")
    print("building subsection index ...")
    ingest_dir(sample_dir, SUBSECTIONS, level="subsections")

    results: dict[str, dict] = {}
    for name, path in (("chapters", CHAPTERS), ("subsections", SUBSECTIONS)):
        store = KnowledgeStore(path)
        chunks = json.loads(path.read_text())
        hits = subs = 0
        per_q: dict[int, tuple[bool, bool]] = {}
        for c in qs:
            team = get_team(c["key"])
            top5 = store.search(c["question"], team, top_k=5)
            h, s = doc_hit(top5, c), section_hit(top5, c)
            hits += h
            subs += s
            per_q[c["id"]] = (h, s)
        results[name] = {
            "hit5": hits / len(qs),
            "sub": subs / len(qs),
            "avg_words": avg_handbook_words(chunks),
            "per_q": per_q,
        }

    lines = ["# Chunking experiment (Part G)", ""]
    for name in ("chapters", "subsections"):
        r = results[name]
        lines.append(f"## {name}: {len(json.loads((CHAPTERS if name == 'chapters' else SUBSECTIONS).read_text()))} chunks")
        lines.append(f"hit@5 Q15-35: {r['hit5']:.0%}")
        lines.append(f"correct-subsection rate: {r['sub']:.0%}")
        lines.append(f"avg handbook chunk: {r['avg_words']:.0f} words")
        lines.append("")
    lines.append("## Q31 vs Q35 (similar numbers, different sections)")
    for qid in (31, 35):
        c = next(c for c in qs if c["id"] == qid)
        ch, su = results["chapters"]["per_q"][qid], results["subsections"]["per_q"][qid]
        lines.append(f"Q{qid} chapters: hit@5={ch[0]} subsection={ch[1]}")
        lines.append(f"Q{qid} subsections: hit@5={su[0]} subsection={su[1]}")
        lines.append(f"expected sections: {c.get('expect_sections')}")
    out = REPO / "eval" / "report_chunking.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
