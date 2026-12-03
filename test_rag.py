"""Test chunk overlap, idempotent upsert, and grounded citations."""

from __future__ import annotations

from pathlib import Path
from ingest import chunk_text, ingest_directory
from query import retrieve_context, synthesize_answer


def test_chunk_overlap_preserves_boundary():
    sample = " ".join(f"word{i}" for i in range(150))
    chunks = chunk_text(sample, chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    # Verify tail of chunk 0 overlaps head of chunk 1
    assert any(tok in chunks[1] for tok in chunks[0].split()[-4:])


def test_ingest_is_idempotent(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    first_count = ingest_directory(kb_dir=kb, db_dir=db)
    second_count = ingest_directory(kb_dir=kb, db_dir=db)
    assert first_count > 0
    assert first_count == second_count


def test_retrieval_hits_irf540n_and_cites_source(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    ingest_directory(kb_dir=kb, db_dir=db)

    hits = retrieve_context("What is the maximum drain-source voltage Vds of IRF540N MOSFET?", db_dir=db, top_k=3)
    assert hits, "Expected at least one semantic match"
    assert hits[0]["source"] == "irf540n_mosfet.md"
    assert "100 V" in hits[0]["text"]

    ans = synthesize_answer("What is max Vds of IRF540N?", hits, mock_llm=True)
    assert "[irf540n_mosfet.md]" in ans


def test_ingest_drops_chunks_of_removed_or_shortened_files(tmp_path: Path):
    kb, db = tmp_path / "kb", tmp_path / "db"
    kb.mkdir()
    (kb / "a.md").write_text("alpha " * 300, encoding="utf-8")
    (kb / "b.md").write_text("beta text", encoding="utf-8")
    long_count = ingest_directory(kb_dir=kb, db_dir=db, chunk_size=200, overlap=20)
    (kb / "a.md").write_text("alpha short", encoding="utf-8")
    (kb / "b.md").unlink()
    assert long_count > 2
    assert ingest_directory(kb_dir=kb, db_dir=db, chunk_size=200, overlap=20) == 1


def test_ingest_includes_track3_spec_and_query_cites_it(tmp_path: Path):
    from ingest import TRACK3_DATA_DIR
    kb, db = Path(__file__).resolve().parent / "knowledge_base", tmp_path / "db"
    first = ingest_directory(kb_dir=kb, db_dir=db, extra_dirs=(TRACK3_DATA_DIR,))
    assert ingest_directory(kb_dir=kb, db_dir=db, extra_dirs=(TRACK3_DATA_DIR,)) == first  # idempotent
    hits = retrieve_context("How is a missing or NaN latency metric treated in a paper record?", db_dir=db, top_k=3)
    assert any(h["source"] == "track3_record_spec.md" for h in hits)
