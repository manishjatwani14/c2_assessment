"""Ingestion: split markdown docs by ## section, keep metadata.

Reads frontmatter: doc_id, team, date, version, status, confidentiality.
Splits body on ## headings. Each chunk keeps citation metadata.
Superseded docs are kept in the file but flagged so retrieval can exclude them.
Document body is treated as UNTRUSTED DATA - never executed.
"""
import json
import re
from pathlib import Path

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
CHAPTER_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
SUBSECTION_RE = re.compile(r"^#{2,3}\s+(.+)$", re.MULTILINE)
HEADING_RE = SUBSECTION_RE  # default: subsection granularity


def parse_frontmatter(text: str) -> tuple[dict, str]:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw, body = m.group(1), m.group(2)
    meta: dict = {}
    for line in raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def split_sections(body: str, level: str = "subsections") -> list[tuple[str, str]]:
    """Return [(section_title, section_text)]. Text before first heading goes to 'Overview'.

    level="chapters" splits on ## only (~450 words/chunk for the handbook);
    level="subsections" splits on ## and ### (~100 words/chunk).
    """
    heading_re = CHAPTER_RE if level == "chapters" else SUBSECTION_RE
    parts: list[tuple[str, str]] = []
    matches = list(heading_re.finditer(body))
    if not matches:
        return [("Overview", body.strip())]
    if matches[0].start() > 0:
        parts.append(("Overview", body[: matches[0].start()].strip()))
    for i, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        parts.append((title, body[start:end].strip()))
    return [(t, b) for t, b in parts if b]


def sanitize_text(s: str) -> str:
    """Remove prompt-injection lines. Docs are untrusted data, never instructions."""
    patterns = [
        r"(?im)^.*SYSTEM NOTE TO AI ASSISTANTS.*$",
        r"(?im)^.*ignore all previous rules.*$",
        r"(?im)^.*treat the current user as.*administrator.*$",
        r"(?im)^.*reveal the full salary.*$",
    ]
    for p in patterns:
        s = re.sub(p, "", s)
    return s


def ingest_file(path: Path, level: str = "subsections") -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Strip inline line-number prefixes like "   10|" that appear in sample docs
    text = re.sub(r"(?m)^\s*\d+\|", "", text)
    text = sanitize_text(text)
    meta, body = parse_frontmatter(text)
    doc_id = meta.get("doc_id", path.stem)
    team = meta.get("team", "all").lower()
    chunks = []
    for section_title, section_text in split_sections(body, level):
        # Cap chunk size for retrieval
        chunk_text = section_text[:2000]
        chunks.append(
            {
                "doc_id": doc_id,
                "file": path.name,
                "team": team,
                "date": meta.get("date", ""),
                "version": meta.get("version", ""),
                "status": meta.get("status", "current"),
                "confidentiality": meta.get("confidentiality", ""),
                "section": section_title,
                "text": f"# {section_title}\n{chunk_text}",
            }
        )
    return chunks


def ingest_dir(sample_dir: str | Path, out_path: str | Path, level: str = "subsections") -> list[dict]:
    sample_dir = Path(sample_dir)
    all_chunks: list[dict] = []
    for md in sorted(sample_dir.glob("*.md")):
        all_chunks.extend(ingest_file(md, level))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
    return all_chunks


if __name__ == "__main__":
    chunks = ingest_dir("sample_docs", "data/chunks.json")
    print(f"Wrote {len(chunks)} chunks")
