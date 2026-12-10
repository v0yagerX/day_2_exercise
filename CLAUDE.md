# CLAUDE.md: Automated Earnings & SEC Filing Diff Analyzer

A Python 3.11 CLI fetches a company's latest 10-Q/10-K from SEC EDGAR. It computes every metric,
quality flag and narrative diff deterministically, then writes `bundle.json` plus a Markdown
memo. Claude only reads the bundle and writes the memo's qualitative sections, using the
`analyze-earnings` skill. **Python does all the math; Claude never does.**

## Architecture (`src/earnings_analyzer/`)

- `models.py`: the frozen Pydantic v2 contracts (bundle schema, numeric conventions,
  `METRIC_CATALOG`, period-label helpers, `FLAG_*` thresholds, `QUALITATIVE_SECTIONS` and the
  memo placeholder markers). It is the single source of truth.
- `fetcher.py`: SEC I/O through edgartools. Covers identity, filing selection (current filing,
  prior sequential, prior-year 10-Q, 8-K Item 2.02 release), XBRL statements (8 quarters + 3
  fiscal years), narrative sections and the transcript. Caches one JSON per accession.
- `metrics.py`: pure pandas math. Catalog metrics, QoQ/YoY deltas, 5 quality flags and the
  period tables.
- `diff_engine.py`: Risk Factors / MD&A extraction and normalization, paragraph alignment,
  added/removed/modified changes, keyword radar, materiality ranking and the cap.
- `pipeline.py`: `FetchResult` -> `AnalysisBundle` (metrics + diffs + merged warnings). No
  I/O and no math of its own.
- `report_scaffold.py`: formatting only. Writes the bundle JSON and the memo (tables, flags,
  EDGAR links, 6 placeholder blocks) and provides `find_unfilled_placeholders`.
- `cli.py`: Typer `earnings-analyzer fetch|build` with friendly errors. Exit codes are 0 ok,
  1 fetch or unexpected error, 2 usage or identity error, 130 interrupted.

Data flow:

```
fetcher.fetch_analysis_inputs -> FetchResult
  -> pipeline.assemble_bundle (metrics.summarize_statements + diff_engine.build_filing_diff)
  -> AnalysisBundle -> report_scaffold.write_artifacts
  -> reports/{TICKER}/{YYYY-MM-DD}_{FORM}_bundle.json + _memo.md   (date = filing date)
  -> analyze-earnings skill replaces the 6 CLAUDE_QUALITATIVE_SECTION blocks in the memo
```

## Setup

- `uv sync` installs the runtime and dev dependencies into `.venv`. Always run tools with
  `uv run ...`.
- `EDGAR_IDENTITY` is required by the SEC, in the format `"Name email"`. Either
  `export EDGAR_IDENTITY="Your Name your.email@example.com"`, or `cp .env.example .env` and edit
  it (`.env` is read from the current directory and is gitignored). If it is unset or has no
  email, the CLI exits 2 with instructions. Never invent an identity for the user.

## Commands

```bash
uv run earnings-analyzer fetch TICKER [--form auto|10-Q|10-K] [--refresh] [--include-amendments] [--transcript PATH]
uv run earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form ...] [--refresh]
                                      [--include-amendments] [--max-diffs 40] [--keywords-file PATH] [--force]
uv run pytest                 # unit tests (network-free)
uv run ruff check .           # lint (E,F,W,I,B,UP,SIM,RUF; line length 100)
uv run ruff format .          # format
```

- `fetch` only fills `data/cache/`. `build` writes the bundle and memo. `--force` overwrites a
  memo that already holds Claude's analysis; without it, a filled memo is kept.
- Both commands also accept `--cache-dir PATH` and `--debug` (tracebacks + debug logs).
- Transcripts: `--transcript PATH`, or the newest `data/transcripts/{TICKER}/*.txt|*.md`.
- `--keywords-file`: JSON `{"topic": ["regex", ...]}` or a JSON list of keywords. It replaces
  the default radar.

## Writing memos

Use the `analyze-earnings` skill (`/analyze-earnings TICKER [transcript-path]`). It builds the
bundle, reads it selectively, replaces each placeholder block (both markers included) and
verifies the result. A finished memo contains no `CLAUDE_QUALITATIVE_SECTION` string. Check with
`report_scaffold.find_unfilled_placeholders(memo_text)`.

## HARD RULES for numbers (Claude)

1. Never compute, round, convert or alter numbers by hand. Every figure in prose must be copied
   verbatim from the Python-generated `bundle.json` or the memo tables rendered from it. No new
   percentages, sums, ratios, growth rates, annualizations or per-share figures.
2. If a number is missing, say it was "not computed by the pipeline". Never derive or estimate
   it. Missing is `None`/`null` (`n/a` in the memo), never 0.
3. Cite sources, for example `(bundle: financials.income[key=gross_margin].yoy_delta)`, or
   `(10-Q filed YYYY-MM-DD, Risk Factors, diff #N)` / `(8-K EX-99.1)` / `(transcript)` for text.
4. Quote guidance only when it appears in the 8-K or transcript text. Keep facts separate from
   interpretation, and acknowledge every relevant warning instead of papering over it.
5. If a needed number is not in the bundle, the fix is a pipeline change (Python + tests), not
   mental math.

## Numeric conventions (defined in `models.py`)

- USD amounts are raw floats as reported in XBRL. Display scaling ($B/$M) happens only in
  `report_scaffold`.
- `unit == "%"` values are percentage points: `53.9` means 53.9 %.
- `delta_unit == "pct"`: relative change `(cur - prior) / abs(prior) * 100`, or `None` when
  either side is missing or `prior == 0`.
- `delta_unit == "bps"`: difference of two `%` values x 100 (+1.2pp == `120.0`).
  `delta_unit == "abs"`: `cur - prior`, used for `x` ratios such as the current ratio.
- `None` means missing. It is never replaced by 0, and NaN/inf never reach a model (`OptFloat`
  coerces them to `None`). Producers record an `AnalysisWarning` instead of guessing.
- Quarterly basis (10-Q): QoQ vs the previous fiscal quarter label, and YoY vs the same quarter
  one year earlier (label arithmetic, never column position). Annual basis (10-K): FY vs prior
  FY, with no QoQ.

## Engineering rules

- `models.py` is the single source of truth. Change it deliberately, then update every
  consumer (fetcher, metrics, diff_engine, pipeline, report_scaffold, cli, the skill, the docs)
  and their tests in the same change. Keep the locked public signatures stable.
- Unit tests are network-free and deterministic: hand-built fixtures, fakes and monkeypatch.
  `tests/conftest.py` clears `EDGAR_IDENTITY` for every test and provides `make_filing_ref()`.
  Any live SEC test must be marked `@pytest.mark.live` and stay out of the default run.
- Library modules never print. Use `logging.getLogger(__name__)` and record non-fatal issues
  as `AnalysisWarning`. Use full type hints and concise docstrings.
- Use only the declared dependencies (`pyproject.toml`). Use `uv add` only deliberately, and
  commit `uv.lock` with it.
- Gitignored, never commit: `data/cache/` (re-fetchable SEC payloads), `data/transcripts/`
  (often licensed), `reports/` (generated bundles and memos) and `.env`.
- Keep SEC traffic modest: rely on the cache, and use `--refresh` only when needed.
