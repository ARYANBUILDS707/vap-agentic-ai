"""Capstone 3 (Research): ReAct loop that screens papers by latency and F1 limits."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import MAX_LATENCY_MS, MIN_F1, TOOL_REGISTRY, screen_record
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import MAX_LATENCY_MS, MIN_F1, TOOL_REGISTRY, screen_record

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 4  # 1 first try + 3 retries; never retry forever
MAX_RETRY_WAIT_S = 25.0


def _retry_wait(resp, attempt: int) -> float:
    """Seconds to wait before the next try. 429 honours a valid Retry-After header."""
    if resp.status_code != 429:
        return 1.0
    try:
        wait = float(resp.headers.get("Retry-After", 4 * (attempt + 1)))
    except (TypeError, ValueError):
        wait = 4.0 * (attempt + 1)
    return min(max(wait, 0.0), MAX_RETRY_WAIT_S)


def _groq_request(payload: dict, key: str, post=requests.post, sleep=time.sleep):
    """POST to Groq with bounded retry on 400/429. Raise HTTPError if the last try still fails."""
    resp = None
    for attempt in range(MAX_ATTEMPTS):
        body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            body["max_tokens"] = 700
        resp = post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=30,
        )
        if resp.status_code not in (400, 429) or attempt == MAX_ATTEMPTS - 1:
            break
        sleep(_retry_wait(resp, attempt))
    resp.raise_for_status()
    return resp


def _compact(row: dict) -> dict:
    """Shrink very long observations so the model sees the key facts, not a wall of JSON."""
    text = json.dumps(row["observation"])
    obs = row["observation"] if len(text) <= 6000 else {"truncated": text[:6000]}
    return {"step": row["step"], "tool": row["tool"], "args": {k: (str(v)[:200]) for k, v in row["args"].items()}, "status": row["status"], "observation": obs}


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_papers|query_standards|pareto_ranker|latency_budget_margin_checker|write_report|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_papers(filepath), query_standards(query_text), pareto_ranker(records), latency_budget_margin_checker(observed_latency_ms, max_latency_ms, unit), write_report(filepath, content), FINAL_ANSWER(). "
                    "Use relative workspace paths (e.g. 'data', 'out/research_report.md') and keep report under 150 words. "
                    "Procedure: (1) read_papers on 'data/paper_abstracts.json' (only .json files are papers; never read .md files). "
                    "(2) pareto_ranker with args {\"records\": <the 'records' list from step 1>}. "
                    "(3) write_report to 'out/research_report.md': targets latency_ms <= 50 and f1_score >= 0.85; "
                    "list PASS, FAIL and quarantined paper_ids, the Pareto front ids, and say ECE-TEST ids are test data. "
                    "(4) Then answer FINAL_ANSWER. Do not repeat a tool call that already succeeded."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": [_compact(t) for t in trace[-5:]]})},
        ],
        "temperature": 0.1,
        "max_tokens": 550,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = _groq_request(payload, key)
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], papers_rel: str) -> dict:
    warm = any("paper_abstracts" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read research JSON directly.", "tool": "read_papers", "args": {"filepath": papers_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Open default root paper index.", "tool": "read_papers", "args": {"filepath": "missing_papers.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by inspecting data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = papers_rel if (papers_rel != "data/paper_abstracts.json") else f"data/{entries[0]}" if entries else papers_rel
            return {"thought": f"Inspect discovered literature file {target}.", "tool": "read_papers", "args": {"filepath": target}}

    paper_obs = next((r["observation"] for r in reversed(trace) if r["tool"] == "read_papers" and r["observation"].get("ok")), {})
    records = paper_obs.get("records", [])
    quarantined = paper_obs.get("quarantined", [])
    if step <= (2 if warm else 4) and not any(r["tool"] == "query_standards" for r in trace):
        return {"thought": "Check target latency and F1 benchmark criteria.", "tool": "query_standards", "args": {"query_text": "latency_ms and f1_score threshold"}}

    if not any(r["tool"] == "pareto_ranker" for r in trace):
        return {"thought": "Rank valid papers on the latency/F1 Pareto front.", "tool": "pareto_ranker", "args": {"records": records}}

    pareto = next((r["observation"] for r in reversed(trace) if r["tool"] == "pareto_ranker" and r["observation"].get("ok")), {})
    report = _build_report(records, quarantined, pareto)
    return {"thought": "Generate cited literature synthesis report.", "tool": "write_report", "args": {"filepath": "out/research_report.md", "content": report}}


def _build_report(records: list[dict], quarantined: list[dict], pareto: dict) -> str:
    """Write a screening report. Every claim cites paper_ids; test records are labelled."""
    states = {"PASS": [], "FAIL": []}
    for r in records:
        states[screen_record(r)].append(r)
    ids = lambda rows: ", ".join(r["paper_id"] for r in rows) or "None"
    front = ", ".join(f"{r['paper_id']} ({r['latency_ms']} ms, F1 {r['f1_score']})" for r in pareto.get("non_dominated", [])) or "None"
    insufficient = ", ".join(f"{q.get('paper_id', 'index ' + str(q['index']))} [{q['reason']}]" for q in quarantined) or "None"
    slow_accurate = [r for r in states["FAIL"] if r["latency_ms"] > MAX_LATENCY_MS and r["f1_score"] >= MIN_F1]
    fast_inaccurate = [r for r in states["FAIL"] if r["latency_ms"] <= MAX_LATENCY_MS and r["f1_score"] < MIN_F1]
    gaps = []
    if slow_accurate:
        gaps.append(f"Accurate models miss the {MAX_LATENCY_MS} ms budget: {ids(slow_accurate)}.")
    if fast_inaccurate:
        gaps.append(f"Fast models miss the F1 {MIN_F1} target: {ids(fast_inaccurate)}.")
    if quarantined:
        gaps.append(f"{len(quarantined)} records report unusable metrics, so they cannot be compared: {insufficient}.")
    test_ids = [r["paper_id"] for r in records if str(r.get("provenance", "")).startswith("author_created")]
    return (
        "# ECE Literature Benchmark Synthesis\n\n"
        f"Targets: latency_ms <= {MAX_LATENCY_MS}, f1_score >= {MIN_F1}.\n\n"
        f"- **Papers Evaluated**: {len(records)}\n"
        f"- **PASS**: {ids(states['PASS'])}\n"
        f"- **FAIL**: {ids(states['FAIL'])}\n"
        f"- **INSUFFICIENT EVIDENCE (quarantined)**: {insufficient}\n"
        f"- **Pareto front (min latency, max F1)**: {front}\n"
        f"- **Production-Ready Studies**: {ids(states['PASS'])}\n\n"
        "## Candidate research gaps\n"
        + ("".join(f"- {g}\n" for g in gaps) or "- None found in the evaluated records.\n")
        + "\n## Caveats\n"
        "- Missing or invalid metrics are never treated as zero.\n"
        f"- Author-created test records ({len(test_ids)}) are test data, not published-paper evidence.\n"
    )


def _grounded_content(trace: list[dict], model_text: str) -> str | None:
    """Rebuild the report body from tool results; keep the model's wording only as a labelled summary."""
    ok = lambda name: next((r["observation"] for r in reversed(trace) if r["tool"] == name and r["observation"].get("ok")), None)
    papers = ok("read_papers")
    if papers is None:
        return None
    pareto = TOOL_REGISTRY["pareto_ranker"](Path("."), papers["records"])  # never trust the model's record subset
    if not pareto.get("ok"):
        return None
    body = _build_report(papers["records"], papers["quarantined"], pareto)
    return body + f"\n## Model summary (unverified)\n{model_text.strip()}\n" if model_text.strip() else body


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    papers_rel: str = "data/paper_abstracts.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    llm_error = None
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        try:
            decision = _mock_decide(step, trace, precedents, papers_rel) if mock_llm else _llm_decide(goal, trace, precedents)
            tool = decision["tool"]
            args = decision.get("args", {})
            if not isinstance(args, dict):
                raise TypeError("Tool args must be a JSON object.")
        except Exception as exc:  # provider or parse failure: record it and stop safely
            llm_error = f"{type(exc).__name__}: {exc}"
            trace.append({"step": step, "thought": "", "tool": "LLM", "args": {}, "status": "error",
                          "observation": {"ok": False, "error": type(exc).__name__, "detail": str(exc)}, "elapsed_ms": 0.0})
            break
        if tool == "FINAL_ANSWER":
            break
        if tool == "write_report" and not mock_llm and isinstance(args.get("content"), str):
            args["content"] = _grounded_content(trace, args["content"]) or args["content"]
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{papers_rel}' in data/ directly before applying edge F1/latency benchmarks."
    if llm_error is None:  # never store a lesson from a failed run
        mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path), "error": llm_error}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Synthesize edge ECE literature benchmarks and flag production studies.")
    ap.add_argument("--papers", default="data/paper_abstracts.json")
    ap.add_argument("--mock-llm", action="store_true")
    ap.add_argument("--workdir", type=Path, default=None, help="Workspace root (default: this folder).")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, workdir=args.workdir, papers_rel=args.papers, mock_llm=args.mock_llm), indent=2))
