# Automated Earnings & SEC Filing Diff Analyzer

Pulls a company's latest 10-Q or 10-K from SEC EDGAR and writes a research memo from it. It
computes growth, margin, cash-flow, dilution and balance-sheet metrics with QoQ/YoY deltas and
runs five earnings-quality red-flag checks. It also diffs the Risk Factors and MD&A sections
against the prior filings and attaches the 8-K earnings release (plus an optional call
transcript). The output is a machine-readable `bundle.json` and a Markdown research memo. A
Claude Code skill then writes the memo's qualitative sections from the bundle.

**Design principle:** Python does all SEC fetching, XBRL parsing, metric math, % / bps deltas
and text diffing, deterministically and testably. Claude only reads the generated bundle for
qualitative analysis and never computes, rounds or alters a number. Every figure in a finished
memo can be traced to `bundle.json`.

## Quickstart

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                        # create .venv, install deps
export EDGAR_IDENTITY="Your Name your.email@example.com"       # required by the SEC: use your own
uv run earnings-analyzer build AMD                             # fetch + compute + write reports
```

Then, in Claude Code from the repository root:

```
/analyze-earnings AMD
```

### SEC identity (`EDGAR_IDENTITY`)

The SEC requires every automated EDGAR client to identify itself with a name and a contact
email, sent in the User-Agent header. Set it in the format `"Name email"`, either by exporting
it or in a `.env` file in the directory you run the CLI from:

```bash
cp .env.example .env    # then fill in the blank EDGAR_IDENTITY line (.env is gitignored)
```

`.env.example` ships with a blank value. If the identity is missing, blank, has no email address
or is still a documentation placeholder (such as `your.email@example.com`), the CLI stops with
exit code 2 and explains how to set it. An exported variable wins over `.env`.

## Commands

```bash
uv run earnings-analyzer [--version] [--debug] COMMAND ...
uv run earnings-analyzer fetch TICKER [--form auto|10-Q|10-K] [--refresh] [--include-amendments]
                                      [--transcript PATH] [--cache-dir PATH] [--debug]
uv run earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form auto|10-Q|10-K]
                                      [--refresh] [--include-amendments] [--max-diffs 40]
                                      [--keywords-file PATH] [--force] [--cache-dir PATH] [--debug]
```

| Option | Meaning |
| --- | --- |
| `--form` | `auto` (default) analyzes the 10-Q or 10-K with the newest period of report (then the newest filing for it). `10-Q` or `10-K` forces one. |
| `--refresh` | Ignore the local cache in `data/cache/` and re-download from SEC EDGAR. |
| `--include-amendments` | Also consider 10-Q/A and 10-K/A filings (excluded by default). An amendment without Risk Factors / MD&A text is replaced by its original (`amendment_partial` warning). |
| `--transcript PATH` | Earnings-call transcript (plain-text `.txt`/`.md`). Default: newest usable file in `data/transcripts/{TICKER}/`. |
| `--out-dir PATH` | Root folder for reports (default `reports`). `build` only. |
| `--max-diffs N` | Keep at most N ranked paragraph diffs per comparison (default 40, minimum 1). `build` only. |
| `--keywords-file PATH` | Custom keyword radar that replaces the default. JSON `{"topic": ["regex", ...]}` or a JSON list of keywords. `build` only. |
| `--force` | Regenerate the memo even if Claude already filled in sections (discards that analysis). `build` only. |
| `--cache-dir PATH` | Local SEC payload cache (default `data/cache`). |
| `--debug` | Full tracebacks and debug logging (before or after the command name). |
| `--version` | Print the version and exit (before the command name). |

- `fetch` shows what would be analyzed (filings, statements, 8-K, transcript, cache folder),
  lists warnings and notes, and only fills the cache.
- `build` runs the whole pipeline and prints a summary table (filings, a `Metrics period` row,
  headline metrics, flags, diff counts and `N warnings, M notes`). It then prints plain,
  never-wrapped lines for scripts: `Bundle: <path>`, `Memo: <path>`, and either a `Next: ...`
  hint (write all sections, or fill the listed pending ones) or `Memo already complete; nothing
  to do.`.
- Exit codes:

| Code | Meaning (panel title) |
| --- | --- |
| 0 | Success. |
| 1 | SEC-side failure ("SEC fetch failed", e.g. unknown ticker, no 10-Q/10-K, or a foreign private issuer that files 20-F/40-F/6-K), an unexpected error, or a filled memo that no longer matches the rebuilt bundle ("Memo was written from a different bundle"). |
| 2 | Usage error, invalid input ("Invalid input": malformed ticker, unusable transcript file) or missing identity ("SEC EDGAR identity required"). |
| 130 | Interrupted. |

## Outputs

`build` writes two files under `reports/{TICKER}/`, named after the analyzed filing's **filing
date** and form (for example `reports/AMD/2026-11-04_10-Q_memo.md`):

- `{YYYY-MM-DD}_{FORM}_bundle.json` is everything the analysis may use:
  - `metadata`: the filings compared (with EDGAR links), run settings (`max_diffs`,
    `radar_topics`), and the 8-K text provenance: `earnings_release_exhibit` (e.g. `EX-99.1`;
    null when the 8-K body text was used), `earnings_release_truncated`, `transcript_truncated`.
  - `financials`: metrics with current, prior QoQ and prior YoY values, deltas and a `note`
    each; the `quality_flags`; `raw_period_table` (up to 8 discrete quarters) and
    `annual_period_table` (up to 3 fiscal years), both `{periods, rows}`, ending at the analyzed
    period and newest first.
  - `filing_diff`: the sequential diff (10-Q vs the prior 10-Q, or 10-K vs the prior 10-K) with
    ranked `diffs`, `diff_counts`, per-section `section_counts` (added / removed / modified
    before the cap), `topic_counts` and `total_diffs_before_cap`, plus the 8-K release and
    transcript text.
  - `filing_diff_yoy`: 10-Q vs the same quarter last year (null for a 10-K).
  - `warnings`: every data gap and note, each with `source`, `code`, `message` and `severity`.
- `{YYYY-MM-DD}_{FORM}_memo.md` is the research memo: source filings (with notes on the 8-K
  exhibit and text completeness), exact metric tables, quality flags, quarterly and annual
  trends, the filing-diff summary, Data Warnings, Notes and methodology. It also has six
  placeholder sections that the Claude Code skill fills in:
  1. Executive Verdict
  2. Financial Quality & Margin Drivers
  3. What Changed in the Filing (Diff Audit)
  4. KPI & Guidance Watch
  5. Steel-Manned Bear Case vs. Bull Case
  6. 3 Concrete Questions to Track Next Quarter

Re-running `build` never overwrites a memo that already holds Claude's analysis unless you pass
`--force`. If the rebuilt bundle renders the same tables, both files are kept as they are. If
the tables changed (other options, `--refresh`, a tool upgrade), `build` writes nothing and
exits 1 so the memo and its bundle never disagree; re-run with `--force` or move the memo aside.

### Warnings and notes

Every non-fatal problem is an `AnalysisWarning` with a stable `code` and a plain-English
message. `severity: "warning"` marks a data-quality gap the analysis must acknowledge (listed
under **Data Warnings** in the memo), for example an unverified fiscal period
(`fiscal_period_label_unverified`), a possible stock split (`possible_stock_split`) or a
possibly stale transcript (`transcript_possibly_stale`). `severity: "info"` marks a benign note
(listed under **Notes**, grouped by code), for example no transcript supplied
(`transcript_not_found`), a concept filled from SEC company facts (`concept_filled_from_facts`),
per-share values restated after a split (`per_share_restated`), a trend table cut at the
analyzed period (`period_table_truncated`), repeated diffs collapsed
(`duplicate_diffs_collapsed`), an amendment being analyzed (`current_filing_is_amendment`),
cache read/write problems (`cache_problems`) or the fiscal-Q1 comparison spanning the annual
report (`sequential_spans_annual_report`).

### What is computed

- **Filing selection:** the sequential comparator is the immediately preceding filing of the
  same form. For a fiscal-Q1 10-Q that is the Q3 10-Q two quarters back: the 10-K in between is
  not diffed (info note `sequential_spans_annual_report`), while the QoQ metrics still compare
  with Q4. The YoY comparator is the same-form filing about one year earlier (within 20 days).
  The 8-K is the Item 2.02 release filed between the period end and the filing date + 10 days.
- **Statements:** standardized XBRL statements from SEC company facts, reconciled with the
  facts reported in the filing itself. The current column is verified against the filing's own
  values; mislabelled tables, and tables missing the prior-period column the filing itself
  reports (e.g. a first 10-K after 40-F reporting), are rebuilt; line items missing from the
  standardized statements are back-filled from company facts for exactly the affected periods
  (`concept_filled_from_facts`); per-share and share-count rows are restated onto the latest
  basis (`per_share_restated`). When the filing's fiscal period cannot be verified, its label
  is left empty: the memo header reads "Fiscal period: unverified (...)" and the metrics use the
  newest statement column, with a warning.
- **Growth & margins:** revenue, gross profit, operating income, net income, diluted EPS, and
  gross / operating / net margin. Q4 diluted EPS and shares, which XBRL rarely reports, are
  derived from the fiscal year and Q1-Q3 when possible (`q4_per_share_derived`), else n/a.
- **Cash & earnings quality:** operating cash flow, CapEx, free cash flow (OCF - CapEx), FCF
  margin, and FCF / net income conversion.
- **Dilution & capital return:** SBC, SBC % of revenue and % of FCF, diluted weighted-average
  shares, dividends and buybacks. A split-like jump in the share count makes the EPS and share
  deltas n/a and the dilution flag "insufficient data" (`possible_stock_split`).
- **Balance sheet:** cash & short-term investments, total debt, net cash, current ratio,
  accounts receivable and inventory. Deltas between totals built from different line items are
  n/a (`inconsistent_composition`).
- **Red flags:**
  - AR or inventory YoY growth outpacing revenue growth by more than 500 bps.
  - FCF / net income below 70% (only evaluated when net income is positive).
  - Diluted share count up more than 2% YoY.
  - SBC above 15% of revenue or 50% of FCF.

  Thresholds live in `src/earnings_analyzer/models.py`.
- **Narrative diff:** Risk Factors and MD&A paragraphs are normalized, aligned and classified
  as added / removed / modified (similarity 0.35 to 0.92; lower is removed + added). A pair
  above 0.92 is a *trivial edit* (typo, punctuation, a same-class synonym such as "may" ->
  "could", a date or period roll-over) and is dropped, unless it is a material small edit: a
  negation, modality or direction flip, an intensity change, a clause of 6+ content words, a
  radar topic appearing or disappearing, or a changed figure in a guidance/outlook sentence.
  Such a diff keeps only the changed sentences (plus one neighbour). Diffs are tagged by a
  keyword radar (guidance, tariff, margin, pricing, AI, capex, litigation, going concern, ...),
  ranked by materiality and capped, with part of the cap reserved for each compared section.

Percent deltas are relative changes. Margin and other % ratio deltas are in basis points
((current % - prior %) x 100); multiples such as the current ratio (x) are plain absolute
differences. Missing data shows as `n/a` (never 0) and is explained by a metric note or a
warning.

## Earnings-call transcripts (optional)

Drop transcripts into `data/transcripts/{TICKER}/` as plain-text `.txt` or `.md` files. The
newest usable file (by modification time) is picked up automatically, or you can pass
`--transcript PATH`. PDF, Word or other binary files are skipped (`transcript_unusable`); an
explicit unusable path is an "Invalid input" error. An auto-discovered file whose name or date
points at another quarter gets a `transcript_possibly_stale` warning. Text beyond 120,000
characters is truncated (`transcript_truncated`). Transcripts are gitignored because they are
often licensed content. See `data/transcripts/README.md`.

## Claude Code workflow

The `analyze-earnings` skill (`.claude/skills/analyze-earnings/SKILL.md`) runs the whole loop:

```
/analyze-earnings AMD
/analyze-earnings AMD data/transcripts/AMD/2026-Q3-call.md
```

The skill works in these steps:

1. Runs `uv run earnings-analyzer build` and reads the `Bundle:` / `Memo:` / `Next:` lines (it
   reports and stops on exit code 1 or 2).
2. Reads the bundle selectively: metrics, flags, ranked diffs, warnings and notes, and the 8-K
   and transcript text.
3. Replaces each placeholder block with citation-backed analysis.
4. Verifies that no placeholder remains, that the generated tables are untouched
   (`report_scaffold.changed_generated_lines`), and that every number it wrote appears in the
   bundle.
5. Prints a short executive readout.

Project rules for Claude are in `CLAUDE.md`.

## Architecture

```
SEC EDGAR (www.sec.gov, data.sec.gov)
        |  edgartools
        v
fetcher.py --------------------> data/cache/{TICKER}/{accession}.json
  ^  (filings, XBRL statements + facts, Risk Factors / MD&A text, 8-K release)
  |
data/transcripts/{TICKER}/  (optional)
        |  FetchResult
        v
pipeline.py --> metrics.py       (metrics, QoQ/YoY deltas, quality flags, trend tables)
            --> diff_engine.py   (section diffs, keyword radar, materiality ranking)
        |  AnalysisBundle  (schemas in models.py)
        v
report_scaffold.py --> reports/{TICKER}/{date}_{form}_bundle.json
                   --> reports/{TICKER}/{date}_{form}_memo.md  (tables + 6 placeholders)
        |
        v
Claude Code skill /analyze-earnings  (reads the bundle, writes the 6 qualitative sections)
```

`cli.py` (Typer) wires it together as the `earnings-analyzer` command. The cache folder name is
`models.fs_safe_component(TICKER)`, so Windows device names stay usable (`CON` -> `_CON`).

## Development

```bash
uv run pytest            # unit tests: network-free and deterministic
uv run ruff check .      # lint
uv run ruff format .     # format
```

`models.py` is the frozen contract shared by every module and the skill. Change it deliberately
and update all consumers and tests together; `tests/test_docs.py` keeps this README, `CLAUDE.md`
and the skill in line with the CLI and the bundle schema. Do not commit `data/cache/`,
`data/transcripts/`, `reports/` or `.env`; they are gitignored.
