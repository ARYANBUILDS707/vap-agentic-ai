"""Capstone 3 (Research): Save benchmark rules and paper records to ChromaDB safely.

Ingestion is idempotent. IDs are stable (file name + line, or paper_id), and IDs
that no longer exist in the source files are deleted, so repeated runs add nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent


def _sync(col, docs: list[str], ids: list[str], metas: list[dict]) -> None:
    """Upsert the given rows and delete rows whose ID is no longer in the source."""
    stale = set(col.get(include=[])["ids"]) - set(ids)
    if stale:
        col.delete(ids=sorted(stale))
    if docs:
        col.upsert(documents=docs, ids=ids, metadatas=metas)


def _paper_rows(data_dir: Path) -> tuple[list[str], list[str], list[dict]]:
    docs, ids, metas = [], [], []
    for p in sorted(data_dir.glob("*.json")):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            print(f"WARNING: skipped unreadable '{p.name}': {exc}")
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("paper_id"), str):
                continue
            doc_id = row["paper_id"]
            if doc_id in ids:
                continue
            docs.append(
                f"{doc_id} | {row.get('title', 'untitled')} | latency_ms={row.get('latency_ms')} | "
                f"f1_score={row.get('f1_score')} | dataset={row.get('dataset')} | hardware={row.get('hardware')}"
            )
            ids.append(doc_id)
            metas.append({"source": p.name, "provenance": str(row.get("provenance", "unspecified"))})
    return docs, ids, metas


def ingest_all(data_dir: Path | None = None, db_dir: Path | None = None) -> dict:
    """Index .md standards and .json paper records. Return the count in each collection."""
    data_dir = data_dir or (BASE_DIR / "data")
    db_dir = db_dir or (BASE_DIR / "capstone_memory")
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))

    specs = client.get_or_create_collection("research_specs")
    docs, ids, metas = [], [], []
    for p in sorted(data_dir.glob("*.md")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            clean = line.strip()
            if len(clean) > 10:
                docs.append(clean)
                ids.append(f"{p.name}::{i}")
                metas.append({"source": p.name})
    _sync(specs, docs, ids, metas)

    papers = client.get_or_create_collection("research_papers")
    _sync(papers, *_paper_rows(data_dir))
    return {"research_specs": specs.count(), "research_papers": papers.count()}


def ingest_domain_kb(data_dir: Path | None = None, db_dir: Path | None = None) -> int:
    """Index data and return the number of benchmark standards (kept for starter callers)."""
    return ingest_all(data_dir, db_dir)["research_specs"]


if __name__ == "__main__":
    counts = ingest_all()
    print(f"Indexed {counts['research_specs']} research benchmark standards and {counts['research_papers']} paper records.")
