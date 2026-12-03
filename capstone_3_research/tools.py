"""Capstone 3 (Research): Six sandboxed paper benchmark tools.

Every tool takes ``workdir`` first and returns a dict.
Success: ``{"ok": True, ...}``. Failure: ``{"ok": False, "error": <ExceptionName>, "detail": <text>}``.
No tool raises to the caller, and no tool reads or writes outside ``workdir``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb

MAX_LATENCY_MS = 50.0
MIN_F1 = 0.85
_UNIT_TO_MS = {"ms": 1.0, "us": 0.001, "s": 1000.0}
_BLOCKED_WRITE_SUFFIXES = {".py", ".env", ".sh", ".toml"}


def _safe_path(workdir: Path, rel: object) -> Path:
    """Resolve ``rel`` inside ``workdir``. Raise PermissionError on escape or hidden files."""
    if not isinstance(rel, str) or not rel.strip():
        raise TypeError("Path must be a non-empty string.")
    root = workdir.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise PermissionError("Path escapes workspace.")
    if any(part.startswith(".") for part in target.relative_to(root).parts):
        raise PermissionError("Hidden files are not accessible.")
    return target


def _wd(workdir) -> Path:
    """Accept str or Path so callers cannot crash a tool with the wrong type."""
    return Path(workdir)


def _error(exc: Exception, **extra: object) -> dict:
    return {"ok": False, "error": type(exc).__name__, "detail": str(exc), **extra}


def _metric_problem(record: dict) -> str | None:
    """Return why a record's latency/F1 cannot be scored, or None when both are safe."""
    for key in ("latency_ms", "f1_score"):
        if key not in record:
            return f"missing_{key}"
        val = record[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"non_numeric_{key}"
        if not math.isfinite(float(val)):
            return f"NaN_or_inf_{key}"
    if record["latency_ms"] <= 0:
        return "non_positive_latency_ms"
    if not 0.0 <= record["f1_score"] <= 1.0:
        return "f1_score_out_of_range"
    return None


def screen_record(record: dict, max_latency_ms: float = MAX_LATENCY_MS, min_f1: float = MIN_F1) -> str:
    """Return PASS, FAIL or INSUFFICIENT_EVIDENCE for one paper record."""
    if not isinstance(record, dict) or _metric_problem(record):
        return "INSUFFICIENT_EVIDENCE"
    ok = record["latency_ms"] <= max_latency_ms and record["f1_score"] >= min_f1
    return "PASS" if ok else "FAIL"


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        workdir = _wd(workdir)
        target = _safe_path(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if not p.name.startswith("."))
        return {"ok": True, "entries": entries}
    except Exception as exc:
        return _error(exc)


def read_papers(workdir: Path, filepath: str) -> dict:
    try:
        workdir = _wd(workdir)
        target = _safe_path(workdir, filepath)
        if target.suffix.lower() != ".json":
            return {"ok": False, "error": "UnsupportedFileType", "detail": "Only .json paper files can be read."}
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir() if p.suffix == ".json") if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": "JSONDecodeError",
                "detail": exc.msg,
                "filepath": filepath,
                "line": exc.lineno,
                "column": exc.colno,
            }
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined, seen = [], [], set()
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not isinstance(row.get("paper_id"), str) or not row["paper_id"].strip():
                quarantined.append({"index": idx, "reason": "malformed_row", "record": row})
                continue
            problem = _metric_problem(row)
            if problem is None and row["paper_id"] in seen:
                problem = "duplicate_paper_id"
            if problem:
                quarantined.append({"index": idx, "paper_id": row["paper_id"], "reason": problem, "record": row})
                continue
            seen.add(row["paper_id"])
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return _error(exc)


def query_standards(workdir: Path, query_text: str) -> dict:
    try:
        workdir = _wd(workdir)
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {"ok": True, "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])]}
    except Exception as exc:
        return _error(exc)


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        workdir = _wd(workdir)
        if not isinstance(content, str):
            raise TypeError("Report content must be a string.")
        target = _safe_path(workdir, filepath)
        if target.suffix.lower() in _BLOCKED_WRITE_SUFFIXES:
            raise PermissionError(f"Writing '{target.suffix}' files is not allowed.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return _error(exc)


def pareto_ranker(workdir: Path, records: list) -> dict:
    """Split records into non-dominated and dominated sets (minimise latency_ms, maximise f1_score).

    Record A dominates B when A is no worse on both metrics and strictly better on one.
    Identical metrics are ties: neither dominates, so both stay non-dominated.
    Records with unsafe metrics go to ``excluded`` and are never treated as zero.
    """
    try:
        workdir = _wd(workdir)
        if not isinstance(records, list):
            raise TypeError("records must be a list of paper dicts.")
        usable, excluded = [], []
        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                excluded.append({"index": idx, "reason": "malformed_row"})
                continue
            problem = _metric_problem(rec)
            pid = rec.get("paper_id", f"index_{idx}")
            if problem:
                excluded.append({"paper_id": pid, "reason": problem})
            else:
                usable.append({"paper_id": pid, "latency_ms": float(rec["latency_ms"]), "f1_score": float(rec["f1_score"])})
        if not usable:
            return {"ok": False, "error": "NoValidRecords", "detail": "No record has safe latency and F1.", "excluded": excluded}

        def dominates(a: dict, b: dict) -> bool:
            no_worse = a["latency_ms"] <= b["latency_ms"] and a["f1_score"] >= b["f1_score"]
            better = a["latency_ms"] < b["latency_ms"] or a["f1_score"] > b["f1_score"]
            return no_worse and better

        front, dominated = [], []
        for rec in usable:
            by = [o["paper_id"] for o in usable if o is not rec and dominates(o, rec)]
            if by:
                dominated.append({**rec, "dominated_by": by})
            else:
                front.append(rec)
        key = lambda r: (r["latency_ms"], -r["f1_score"], str(r["paper_id"]))
        return {
            "ok": True,
            "non_dominated": sorted(front, key=key),
            "dominated": sorted(dominated, key=key),
            "excluded": excluded,
        }
    except Exception as exc:
        return _error(exc)


def latency_budget_margin_checker(
    workdir: Path,
    observed_latency_ms: float,
    max_latency_ms: float = MAX_LATENCY_MS,
    unit: str = "ms",
) -> dict:
    """Compute margin_ms = max - observed. Margin >= 0 is within_budget, otherwise over_budget.

    Both values must be in ``unit`` (ms, us or s). Output is always in milliseconds.
    """
    try:
        workdir = _wd(workdir)
        if unit not in _UNIT_TO_MS:
            return {"ok": False, "error": "InvalidUnit", "detail": f"Unit must be one of {sorted(_UNIT_TO_MS)}."}
        for name, val in (("observed_latency_ms", observed_latency_ms), ("max_latency_ms", max_latency_ms)):
            if val is None:
                return {"ok": False, "error": "MissingValue", "detail": f"{name} is required."}
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                return {"ok": False, "error": "InvalidNumber", "detail": f"{name} must be a finite number."}
        factor = _UNIT_TO_MS[unit]
        observed, budget = float(observed_latency_ms) * factor, float(max_latency_ms) * factor
        if observed < 0 or budget <= 0:
            return {"ok": False, "error": "InvalidNumber", "detail": "Latency must be >= 0 and budget must be > 0."}
        margin = round(budget - observed, 6)
        return {
            "ok": True,
            "observed_latency_ms": round(observed, 6),
            "max_latency_ms": round(budget, 6),
            "margin_ms": margin,
            "status": "within_budget" if margin >= 0 else "over_budget",
        }
    except Exception as exc:
        return _error(exc)


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "pareto_ranker": pareto_ranker,
    "latency_budget_margin_checker": latency_budget_margin_checker,
}
