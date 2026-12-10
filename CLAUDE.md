# CLAUDE.md: Automated Earnings & SEC Filing Diff Analyzer

A Python 3.11 CLI fetches a company's latest 10-Q/10-K from SEC EDGAR. It computes every metric,
quality flag and narrative diff deterministically, then writes `bundle.json` plus a Markdown
memo. Claude only reads the bundle and writes the memo's qualitative sections, using the
`analyze-earnings` skill. **Python does all the math; Claude never does.**

## Architecture (`src/earnings_analyzer/`)

- `models.py`: the frozen Pydantic v2 contracts (bundle schema, numeric conventions,
  `METRIC_CATALOG`, period-label helpers, `FLAG_*` thresholds, `QUALITATIVE_SECTIONS`, the memo
  placeholder markers, `fs_safe_component`). It is the single source of truth.
- `fetcher.py`: SEC I/O through edgartools (imported as `edgar`). Identity, filing selection
  (newest period of report, prior sequential, prior-year 10-Q, 8-K Item 2.02 release),
  statements from SEC company facts reconciled with the filing's own XBRL facts (current column
  verified, mislabelled tables rebuilt, missing concepts back-filled, per-share rows restated),
  narrative sections and the transcript. Caches one JSON per accession.
- `metrics.py`: pure pandas math. Catalog metrics, QoQ/YoY deltas, 5 quality flags, Q4
  per-share derivation, stock-split and composition checks, and trend tables of up to 8
  quarters / 3 fiscal years ending at the analyzed period, newest first.
- `diff_engine.py`: Risk Factors / MD&A extraction and normalization, paragraph alignment,
  added/removed/modified changes, keyword radar, materiality ranking, per-section floor and cap.
- `pipeline.py`: `FetchResult` -> `AnalysisBundle` (metrics + diffs + merged warnings). No
  I/O and no math of its own.
- `report_scaffold.py`: formatting only. Writes the bundle JSON and the memo (tables, flags,
  EDGAR links, 6 placeholder blocks, Data Warnings and Notes) and provides
  `find_unfilled_placeholders`, `changed_generated_lines` and `generated_segments`.
- `cli.py`: Typer `earnings-analyzer fetch|build` with friendly error panels.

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
  `export EDGAR_IDENTITY="Your Name your.email@example.com"` with real details, or
  `cp .env.example .env` and fill in the blank line (`.env` is read from the current directory
  and is gitignored). Unset, blank, email-less or documentation-placeholder identities make the
  CLI exit 2 with instructions. Never invent an identity for the user.

## Commands

```bash
uv run earnings-analyzer [--version] [--debug] fetch|build ...
uv run earnings-analyzer fetch TICKER [--form auto|10-Q|10-K] [--refresh] [--include-amendments]
                                      [--transcript PATH] [--cache-dir PATH] [--debug]
uv run earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form ...]
                                      [--refresh] [--include-amendments] [--max-diffs 40]
                                      [--keywords-file PATH] [--force] [--cache-dir PATH] [--debug]
uv run pytest                 # unit tests (network-free)
uv run ruff check .           # lint (E,F,W,I,B,UP,SIM,RUF; line length 100)
uv run ruff format .          # format
```

- `fetch` only fills `data/cache/{TICKER}/` (`fs_safe_component(TICKER)`) and prints warnings
  and notes. `build` writes the bundle and memo, prints a summary table, then plain
  `Bundle: <path>` and `Memo: <path>` lines and one of `Next: ...` / `Memo already complete;
  nothing to do.`. `--max-diffs` must be >= 1.
- Exit codes: 0 ok; 1 SEC fetch failure ("SEC fetch failed"), unexpected error, or a filled memo
  that no longer matches the rebuilt bundle ("Memo was written from a different bundle"); 2 usage
  error, invalid input ("Invalid input": malformed ticker, unusable transcript file) or identity
  error ("SEC EDGAR identity required"); 130 interrupted.
- Transcripts: `--transcript PATH` (plain-text `.txt`/`.md`), or the newest usable
  `data/transcripts/{TICKER}/*.txt|*.md` by modification time.
- `--keywords-file`: JSON `{"topic": ["regex", ...]}` or a JSON list of keywords. It replaces
  the default radar.

## Writing memos

Use the `analyze-earnings` skill (`/analyze-earnings TICKER [transcript-path]`). It builds the
bundle, reads it selectively, replaces each placeholder block (both markers included) and
verifies the result. A finished memo contains no `CLAUDE_QUALITATIVE_SECTION` string
(`report_scaffold.find_unfilled_placeholders(memo_text)` returns `[]`) and
`report_scaffold.changed_generated_lines(memo_text, bundle)` returns `[]`.

Re-running `build` without `--force` never rewrites a memo that holds analysis
(`ReportArtifacts.memo_preserved`). A same-input rebuild keeps both files; when the memo's
generated text no longer matches the rebuilt bundle, `report_scaffold.StaleMemoError` is raised,
nothing is written and the CLI exits 1. `--force` regenerates both files and discards the analysis.

## HARD RULES for numbers (Claude)

1. Never compute, round, convert or alter numbers by hand. Every figure in prose must be copied
   verbatim from the Python-generated `bundle.json` or the memo tables rendered from it. No new
   percentages, sums, ratios, growth rates, annualizations or per-share figures.
2. If a number is missing, say it was "not computed by the pipeline". Never derive or estimate
   it. Missing is `None`/`null` (`n/a` in the memo), never 0.
3. Cite sources, for example `(bundle: financials.income[key=gross_margin].yoy_delta)`, or
   `(10-Q filed YYYY-MM-DD, Risk Factors, diff #N)` / `(8-K filed YYYY-MM-DD, EX-99.1)` (the
   exhibit in `metadata.earnings_release_exhibit`) / `(transcript)` for text.
4. Quote guidance only when it appears in the 8-K or transcript text. Keep facts separate from
   interpretation, and acknowledge every relevant `severity="warning"` item instead of papering
   over it.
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
  coerces them to `None`). Producers record an `AnalysisWarning` instead of guessing; deltas
  across a possible stock split or unlike cash/debt compositions are `None` with a note.
- Quarterly basis (10-Q): QoQ vs the previous fiscal quarter label, and YoY vs the same quarter
  one year earlier (label arithmetic, never column position). Annual basis (10-K): FY vs prior
  FY, with no QoQ. A fiscal-Q1 10-Q's sequential *narrative* diff is vs the Q3 10-Q (the 10-K in
  between is not diffed; info `sequential_spans_annual_report`).
- When `FilingRef.fiscal_period_label` is `None` (unverified), metrics use the newest statement
  column and the memo header says "unverified"; consumers select columns by label, never position.

## Engineering rules

- `models.py` is the single source of truth. Change it deliberately, then update every
  consumer (fetcher, metrics, diff_engine, pipeline, report_scaffold, cli, the skill, the docs)
  and their tests in the same change. Keep the locked public signatures stable.
- Warnings: `AnalysisWarning.severity="info"` for benign notes (no transcript, derived or
  back-filled values, restated per-share data, truncated trend tables, cache problems);
  `"warning"` (default) for data-quality gaps the analysis must acknowledge. Messages are plain
  English: no `None`, Python reprs or tracebacks. The memo lists warnings under Data Warnings
  and info items under Notes.
- Unit tests are network-free and deterministic: hand-built fixtures, fakes and monkeypatch.
  `tests/conftest.py` clears `EDGAR_IDENTITY` for every test and provides `make_filing_ref()`;
  `tests/bundle_factory.py` builds realistic bundles. `tests/test_docs.py` guards these docs.
  Any live SEC test must be marked `@pytest.mark.live` (deselect with `-m "not live"`).
- Library modules never print. Use `logging.getLogger(__name__)` and record non-fatal issues
  as `AnalysisWarning`. Use full type hints and concise docstrings.
- Use only the declared dependencies (`pyproject.toml`). Use `uv add` only deliberately, and
  commit `uv.lock` with it.
- Gitignored, never commit: `data/cache/` (re-fetchable SEC payloads), `data/transcripts/`
  (often licensed), `reports/` (generated bundles and memos) and `.env`.
- Keep SEC traffic modest: rely on the cache, and use `--refresh` only when needed.
