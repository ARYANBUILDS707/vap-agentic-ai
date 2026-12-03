# Capstone 3 — ECE Literature Benchmark Agent

Checks research abstracts against edge latency and F1 score targets, isolates bad rows, and recalls AAR rules across runs.

## Run Baseline
```powershell
uv run python capstone_3_research/ingest.py
uv run python capstone_3_research/agent.py --mock-llm
uv run python capstone_3_research/agent.py
uv run pytest capstone_3_research/test_tools.py -v
```

## Day 4 Mandatory Extensions (Required for Originality Score)
1. **Expand `data/`**: Add 10+ realistic Edge AI / TinyML / ECE paper records to `paper_abstracts.json` (including Pareto trade-offs across latency, F1, SRAM footprint, and power) plus 1 new `.md` benchmark guideline document.
2. **Add 2 Custom Registered Tools in `tools.py` (`TOOL_REGISTRY`)** — ideas (define your own spec using C-S-F-V):
   - `find_pareto_frontier(workdir, records)` — return non-dominated papers optimizing lower latency and higher F1 simultaneously, rejecting NaN/null metrics safely.
   - `export_bibtex_summary(workdir, qualified_records, filepath)` — generate clean BibTeX citation entries inside `out/` with strict path sandboxing.
3. **Hardening & Custom Unit Tests**: Verify `read_papers`, `list_dir`, and `write_report` reject `null`, `"NaN"`, wrong root JSON types, and `../../` path escapes cleanly; add custom tests in `test_tools.py`.

## Day 4 Implementation Status
- **Data**: `paper_abstracts.json` holds 3 starter + 12 author-created records (`ECE-TEST-*`, test data, not published papers), including 5 fault records (string `"NaN"`, `null`, negative latency, F1 > 1, missing field). `data/track3_record_spec.md` is the custom spec and is indexed by `ingest.py`.
- **Ingest**: `ingest_all()` is idempotent and prunes stale IDs; run it twice and the counts stay equal.
- **Tools** (`TOOL_REGISTRY`, 6 total): `pareto_ranker(records)` and `latency_budget_margin_checker(observed_latency_ms, max_latency_ms=50.0, unit="ms")` join the four starter tools.
- **Hardening**: all file tools are sandboxed to the workdir (no `../`, absolute paths or dotfiles); bad metrics are quarantined with the raw record, never scored as 0; malformed JSON returns file/line; Groq 400/429 retries at most 4 attempts (`_groq_request`) and a provider failure ends the run with an `error` key instead of a crash.
- **AAR metric**: trace `steps`. Run 2 (warm memory) must use fewer steps than Run 1 (cold). Verified across two separate processes.

```powershell
uv run pytest -q
uv run python -m capstone_3_research.agent --mock-llm --workdir <empty-dir-with-data-copy>
```
