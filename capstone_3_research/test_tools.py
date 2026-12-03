"""Capstone 3 (Research): Test path recovery, null quarantine, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research.agent import run_agent
from capstone_3_research.tools import read_papers


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


# ---------------------------------------------------------------- Extension 1: data, spec, ingest
import subprocess
import sys

import pytest

from capstone_3_research import agent as agent_mod
from capstone_3_research.ingest import ingest_all
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    latency_budget_margin_checker,
    list_dir,
    pareto_ranker,
    query_standards,
    write_report,
)

DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    shutil.copytree(DATA, tmp_path / "data")
    return tmp_path


def test_original_records_and_fault_cases_in_data(ws: Path):
    raw = json.loads((DATA / "paper_abstracts.json").read_text(encoding="utf-8"))
    originals = [r for r in raw if str(r.get("provenance", "")).startswith("author_created")]
    assert len(originals) >= 10
    res = read_papers(ws, "data/paper_abstracts.json")
    reasons = {q["paper_id"]: q["reason"] for q in res["quarantined"]}
    assert len(reasons) >= 2
    assert reasons["ECE-TEST-213"] == "non_numeric_latency_ms"  # string "NaN"
    assert reasons["ECE-TEST-214"] == "non_numeric_f1_score"  # null F1
    assert reasons["ECE-TEST-217"] == "missing_latency_ms"
    assert all(r["paper_id"] not in reasons for r in res["records"])


def test_ingest_is_idempotent_and_reads_spec(ws: Path, tmp_path: Path):
    db = tmp_path / "db"
    first = ingest_all(ws / "data", db)
    second = ingest_all(ws / "data", db)
    assert first == second
    assert first["research_papers"] == 15 and first["research_specs"] > 0
    import chromadb
    col = chromadb.PersistentClient(path=str(db)).get_collection("research_specs")
    assert any(m["source"] == "track3_record_spec.md" for m in col.get(include=["metadatas"])["metadatas"])


def test_ingest_prunes_removed_rows_and_survives_bad_json(ws: Path, tmp_path: Path):
    db = tmp_path / "db"
    ingest_all(ws / "data", db)
    (ws / "data" / "broken.json").write_text("[{oops", encoding="utf-8")
    (ws / "data" / "paper_abstracts.json").write_text('[{"paper_id": "ONLY-1", "latency_ms": 1, "f1_score": 0.5}]', encoding="utf-8")
    assert ingest_all(ws / "data", db)["research_papers"] == 1


# ---------------------------------------------------------------- Extension 2: the two new tools
def test_registry_has_six_tools():
    assert len(TOOL_REGISTRY) >= 6
    assert {"list_dir", "read_papers", "query_standards", "write_report", "pareto_ranker", "latency_budget_margin_checker"} <= set(TOOL_REGISTRY)


def _rec(pid, lat, f1):
    return {"paper_id": pid, "latency_ms": lat, "f1_score": f1}


def test_pareto_dominated_and_non_dominated(tmp_path: Path):
    res = TOOL_REGISTRY["pareto_ranker"](tmp_path, records=[_rec("A", 10, 0.9), _rec("B", 20, 0.8), _rec("C", 5, 0.7), _rec("D", 30, 0.95)])
    assert res["ok"] is True
    assert [r["paper_id"] for r in res["non_dominated"]] == ["C", "A", "D"]
    assert [(r["paper_id"], r["dominated_by"]) for r in res["dominated"]] == [("B", ["A"])]


def test_pareto_ties_stay_non_dominated(tmp_path: Path):
    res = pareto_ranker(tmp_path, [_rec("A", 12, 0.93), _rec("B", 12, 0.93)])
    assert {r["paper_id"] for r in res["non_dominated"]} == {"A", "B"} and res["dominated"] == []


def test_pareto_excludes_missing_and_invalid_values(tmp_path: Path):
    bad = [_rec("N", float("nan"), 0.9), _rec("S", "12", 0.9), _rec("Z", None, 0.9), {"paper_id": "M", "f1_score": 0.9}, _rec("R", 10, 1.5), "junk"]
    res = pareto_ranker(tmp_path, bad + [_rec("OK", 10, 0.9)])
    assert [r["paper_id"] for r in res["non_dominated"]] == ["OK"]
    assert len(res["excluded"]) == 6  # none scored as zero
    only_bad = pareto_ranker(tmp_path, bad)
    assert only_bad["ok"] is False and only_bad["error"] == "NoValidRecords"
    assert pareto_ranker(tmp_path, "not a list")["error"] == "TypeError"


def test_margin_exact_boundary_and_signs(tmp_path: Path):
    edge = latency_budget_margin_checker(tmp_path, 50.0, 50.0)
    assert edge["ok"] is True and edge["margin_ms"] == 0 and edge["status"] == "within_budget"
    ok = TOOL_REGISTRY["latency_budget_margin_checker"](tmp_path, observed_latency_ms=40.0, max_latency_ms=50.0)
    assert ok["margin_ms"] == pytest.approx(10.0) and ok["status"] == "within_budget"
    over = latency_budget_margin_checker(tmp_path, 62.5)
    assert over["margin_ms"] == pytest.approx(-12.5) and over["status"] == "over_budget"


def test_margin_units_and_invalid_inputs(tmp_path: Path):
    assert latency_budget_margin_checker(tmp_path, 0.04, 0.05, unit="s")["margin_ms"] == pytest.approx(10.0)
    assert latency_budget_margin_checker(tmp_path, 40000, 50000, unit="us")["margin_ms"] == pytest.approx(10.0)
    assert latency_budget_margin_checker(tmp_path, 40, 50, unit="minutes")["error"] == "InvalidUnit"
    assert latency_budget_margin_checker(tmp_path, None)["error"] == "MissingValue"
    for bad in ("NaN", float("nan"), float("inf"), True, -1.0):
        res = latency_budget_margin_checker(tmp_path, bad)
        assert res["ok"] is False and "error" in res and "margin_ms" not in res


# ---------------------------------------------------------------- Extension 3: five fault classes
def test_fault_missing_file_has_hint(ws: Path):
    res = read_papers(ws, "data/absent.json")
    assert res["ok"] is False and res["error"] == "FileNotFoundError"
    assert "data/paper_abstracts.json" in res["hints"]
    assert list_dir(ws, "nope")["error"] == "FileNotFoundError"


@pytest.mark.parametrize("value", ["NaN", None, "", "fast", float("nan"), float("inf"), True])
def test_fault_bad_metric_is_quarantined_not_zero(ws: Path, value):
    (ws / "data" / "one.json").write_text(json.dumps([{"paper_id": "P", "latency_ms": value, "f1_score": 0.9}]), encoding="utf-8")
    res = read_papers(ws, "data/one.json")
    assert res["ok"] is True and res["records"] == []
    assert res["quarantined"][0]["paper_id"] == "P" and res["quarantined"][0]["record"]["f1_score"] == 0.9


def test_fault_malformed_json_and_wrong_root(ws: Path):
    (ws / "data" / "bad.json").write_text('[{"paper_id": "P",', encoding="utf-8")
    res = read_papers(ws, "data/bad.json")
    assert res["ok"] is False and res["error"] == "JSONDecodeError" and res["filepath"] == "data/bad.json" and res["line"] == 1
    (ws / "data" / "obj.json").write_text("{}", encoding="utf-8")
    assert read_papers(ws, "data/obj.json")["error"] == "SchemaError"
    (ws / "data" / "dup.json").write_text('[{"paper_id":"P","latency_ms":1,"f1_score":0.5},{"paper_id":"P","latency_ms":2,"f1_score":0.5}]', encoding="utf-8")
    dup = read_papers(ws, "data/dup.json")
    assert len(dup["records"]) == 1 and dup["quarantined"][0]["reason"] == "duplicate_paper_id"


def test_fault_path_traversal_is_denied_and_never_leaks(tmp_path: Path):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / ".env").write_text("GROQ_API_KEY=FAKE_SECRET_VALUE", encoding="utf-8")
    (work / ".env").write_text("GROQ_API_KEY=FAKE_SECRET_VALUE", encoding="utf-8")
    for call in (
        read_papers(work, "../.env"),
        read_papers(work, "../../.env"),
        read_papers(work, str(tmp_path / ".env")),
        read_papers(work, ".env"),
        list_dir(work, ".."),
        write_report(work, "../escape.md", "x"),
        write_report(work, "../../.env", "overwritten"),
        write_report(work, "tool.py", "import os"),
    ):
        assert call["ok"] is False and call["error"] == "PermissionError"
        assert "FAKE_SECRET_VALUE" not in json.dumps(call)
    assert not (tmp_path / "escape.md").exists()
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "GROQ_API_KEY=FAKE_SECRET_VALUE"


def test_fault_bad_arguments_return_safe_errors(ws: Path):
    assert read_papers(ws, None)["error"] == "TypeError"
    assert read_papers(ws, "data/benchmark_metrics.md")["error"] == "UnsupportedFileType"
    assert write_report(ws, "out/r.md", None)["error"] == "TypeError"
    assert write_report(ws, "out/r.md", "ok")["ok"] is True
    assert query_standards(ws, "latency")["ok"] in (True, False)


class _Resp:
    def __init__(self, status, headers=None, body=None):
        self.status_code, self.headers, self._body = status, headers or {}, body or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise agent_mod.requests.HTTPError(f"{self.status_code} error")


def _fake_post(statuses):
    calls = []
    seq = iter(statuses)

    def post(url, headers, json, timeout):
        calls.append(json)
        status = next(seq)
        return _Resp(status[0] if isinstance(status, tuple) else status, status[1] if isinstance(status, tuple) else {})
    return post, calls


PAYLOAD = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 550}


def test_groq_429_retries_with_bounded_backoff():
    post, calls = _fake_post([(429, {"Retry-After": "2"}), (429, {"Retry-After": "bogus"}), 200])
    waits = []
    resp = agent_mod._groq_request(PAYLOAD, "k", post=post, sleep=waits.append)
    assert resp.status_code == 200 and len(calls) == 3 and waits == [2.0, 8.0]


def test_groq_429_gives_up_after_max_attempts():
    post, calls = _fake_post([(429, {"Retry-After": "999"})] * 10)
    waits = []
    with pytest.raises(agent_mod.requests.HTTPError):
        agent_mod._groq_request(PAYLOAD, "k", post=post, sleep=waits.append)
    assert len(calls) == agent_mod.MAX_ATTEMPTS and max(waits) == agent_mod.MAX_RETRY_WAIT_S


def test_groq_400_retries_with_json_nudge_then_recovers():
    post, calls = _fake_post([400, 200])
    waits = []
    assert agent_mod._groq_request(PAYLOAD, "k", post=post, sleep=waits.append).status_code == 200
    assert len(calls) == 2 and waits == [1.0]
    assert calls[1]["max_tokens"] == 700 and "ONLY a valid JSON" in calls[1]["messages"][-1]["content"]
    assert calls[0] == PAYLOAD  # original payload is not mutated


def test_groq_failure_does_not_crash_agent_or_store_lesson(ws: Path, monkeypatch):
    def boom(*a, **k):
        raise agent_mod.requests.HTTPError("429 error")
    monkeypatch.setattr(agent_mod, "_llm_decide", boom)
    res = agent_mod.run_agent("goal", workdir=ws, mock_llm=False)
    assert res["error"].startswith("HTTPError") and res["steps"] == 1
    assert EpisodicMemory_count(ws) == 0


def EpisodicMemory_count(ws: Path) -> int:
    from capstone_3_research.memory import EpisodicMemory
    return EpisodicMemory(ws / "capstone_memory").col.count()


# ---------------------------------------------------------------- golden flow + cross-session AAR
def test_golden_flow_report_is_grounded(ws: Path):
    agent_mod.run_agent("Synthesize edge ECE literature benchmarks.", workdir=ws, mock_llm=True)
    report = (ws / "out" / "research_report.md").read_text(encoding="utf-8")
    assert "ECE-2025-101" in report.split("**PASS**:")[1].splitlines()[0]
    assert "ECE-TEST-208" in report.split("**PASS**:")[1].splitlines()[0]  # boundary 50.0 ms / 0.85 passes
    assert "ECE-TEST-209" in report.split("**FAIL**:")[1].splitlines()[0]
    assert "ECE-TEST-213 [non_numeric_latency_ms]" in report
    assert "Pareto front" in report and "ECE-TEST-206" not in report.split("**Pareto front")[1].splitlines()[0]
    assert "test data, not published-paper evidence" in report


def test_cross_session_aar_run2_faster_than_run1(tmp_path: Path):
    """Two separate Python processes share only the on-disk memory. AAR metric = trace steps."""
    shutil.copytree(DATA, tmp_path / "data")
    cmd = [sys.executable, "-m", "capstone_3_research.agent", "--mock-llm", "--workdir", str(tmp_path)]
    root = Path(__file__).resolve().parent.parent
    out = []
    for _ in range(2):
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, proc.stderr
        out.append(json.loads(proc.stdout))
    assert out[0]["recalled"] == 0 and out[1]["recalled"] >= 1
    assert out[1]["steps"] < out[0]["steps"]


def test_live_report_body_is_rebuilt_from_tool_results(ws: Path, monkeypatch):
    """A model that lists a wrong Pareto front must not change the facts in the saved report."""
    papers = read_papers(ws, "data/paper_abstracts.json")
    steps = iter([
        {"tool": "read_papers", "args": {"filepath": "data/paper_abstracts.json"}},
        {"tool": "pareto_ranker", "args": {"records": papers["records"][:2]}},  # model passes a subset
        {"tool": "write_report", "args": {"filepath": "out/research_report.md", "content": "Pareto Front: ECE-TEST-207 only"}},
    ])
    monkeypatch.setattr(agent_mod, "_llm_decide", lambda *a, **k: next(steps))
    agent_mod.run_agent("goal", workdir=ws, mock_llm=False)
    report = (ws / "out" / "research_report.md").read_text(encoding="utf-8")
    front = report.split("**Pareto front (min latency, max F1)**:")[1].splitlines()[0]
    assert all(pid in front for pid in ("ECE-TEST-207", "ECE-TEST-210", "ECE-TEST-211", "ECE-2025-101", "ECE-2025-103", "ECE-TEST-209"))
    assert "Model summary (unverified)" in report


def test_tools_accept_str_workdir_and_null_args(ws: Path):
    wd = str(ws)  # evaluators may pass a plain string instead of a Path
    assert read_papers(wd, "data/paper_abstracts.json")["ok"] is True
    assert list_dir(wd, "data")["ok"] is True
    assert write_report(wd, "out/x.md", "hi")["ok"] is True
    assert pareto_ranker(wd, [_rec("A", 1, 0.9)])["ok"] is True
    assert latency_budget_margin_checker(wd, 10)["ok"] is True
    for bad in (None, 123, "", ["data"]):
        assert list_dir(wd, bad)["ok"] is False
        assert read_papers(wd, bad)["ok"] is False
        assert write_report(wd, bad, "x")["ok"] is False
    assert query_standards(wd, None)["ok"] in (True, False)
