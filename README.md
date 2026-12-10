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
export EDGAR_IDENTITY="Your Name your.email@example.com"       # required by the SEC
uv run earnings-analyzer build AMD                             # fetch + compute + write reports
```

Then, in Claude Code from the repository root:

```
/analyze-earnings AMD
```

### SEC identity (`EDGAR_IDENTITY`)

The SEC requires every automated EDGAR client to identify itself with a name and a contact
email, sent in the User-Agent header. Set it in the format `"Name email"`, either by exporting
it or in a `.env` file:

```bash
cp .env.example .env    # then edit the EDGAR_IDENTITY line (.env is gitignored)
```

If it is missing or has no email address, the CLI stops with exit code 2 and explains how to
set it.

## Commands

```bash
uv run earnings-analyzer fetch TICKER [--form auto|10-Q|10-K] [--refresh] [--include-amendments] [--transcript PATH]
uv run earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form auto|10-Q|10-K]
                                      [--refresh] [--include-amendments] [--max-diffs 40]
                                      [--keywords-file PATH] [--force]
```

| Option | Meaning |
| --- | --- |
| `--form` | `auto` (default) analyzes the newest 10-Q or 10-K. `10-Q` or `10-K` forces one. |
| `--refresh` | Ignore the local cache in `data/cache/` and re-download from SEC EDGAR. |
| `--include-amendments` | Also consider 10-Q/A and 10-K/A filings (excluded by default). |
| `--transcript PATH` | Earnings-call transcript (`.txt`/`.md`). Default: newest file in `data/transcripts/{TICKER}/`. |
| `--out-dir PATH` | Root folder for reports (default `reports`). |
| `--max-diffs N` | Keep at most N ranked paragraph diffs per comparison (default 40). |
| `--keywords-file PATH` | Custom keyword radar that replaces the default. JSON `{"topic": ["regex", ...]}` or a JSON list of keywords. |
| `--force` | Regenerate the memo even if Claude already filled in sections. |
| `--cache-dir PATH` | Local SEC payload cache (default `data/cache`). |
| `--debug` | Full tracebacks and debug logging. |

- `fetch` shows what would be analyzed (filings, statements, 8-K, transcript) and only fills
  the cache.
- `build` runs the whole pipeline and prints a summary with the output paths.
- Exit codes: 0 success, 1 fetch or unexpected error, 2 usage or identity error, 130
  interrupted.

## Outputs

`build` writes two files under `reports/{TICKER}/`, named after the analyzed filing's **filing
date** and form (for example `reports/AMD/2026-11-04_10-Q_memo.md`):

- `{YYYY-MM-DD}_{FORM}_bundle.json` is everything the analysis may use, with this layout:
  - `metadata`: the filings compared, with EDGAR links, and run settings.
  - `financials`: metrics with current, prior QoQ and prior YoY values and deltas, the
    `quality_flags`, and 8-quarter and 3-year period tables.
  - `filing_diff`: the sequential diff (10-Q vs the prior 10-Q, or 10-K vs the prior 10-K),
    plus the 8-K release and transcript text.
  - `filing_diff_yoy`: 10-Q vs the same quarter last year.
  - `warnings`: every data gap.
- `{YYYY-MM-DD}_{FORM}_memo.md` is the research memo. It contains exact metric tables, quality
  flags, quarterly and annual trends, the filing-diff summary, data warnings and methodology.
  It also has six placeholder sections that the Claude Code skill fills in:
  1. Executive Verdict
  2. Financial Quality & Margin Drivers
  3. What Changed in the Filing (Diff Audit)
  4. KPI & Guidance Watch
  5. Steel-Manned Bear Case vs. Bull Case
  6. 3 Concrete Questions to Track Next Quarter

Re-running `build` refreshes the bundle but never overwrites a memo that already holds Claude's
analysis unless you pass `--force`.

### What is computed

- **Growth & margins:** revenue, gross profit, operating income, net income, diluted EPS, and
  gross / operating / net margin.
- **Cash & earnings quality:** operating cash flow, CapEx, free cash flow (OCF - CapEx), FCF
  margin, and FCF / net income conversion.
- **Dilution & capital return:** SBC, SBC % of revenue and % of FCF, diluted weighted-average
  shares, dividends and buybacks.
- **Balance sheet:** cash & short-term investments, total debt, net cash, current ratio,
  accounts receivable and inventory.
- **Red flags:**
  - AR or inventory YoY growth outpacing revenue growth by more than 500 bps.
  - FCF / net income below 70% (only evaluated when net income is positive).
  - Diluted share count up more than 2% YoY.
  - SBC above 15% of revenue or 50% of FCF.

  Thresholds live in `src/earnings_analyzer/models.py`.
- **Narrative diff:** Risk Factors and MD&A paragraphs are aligned and classified as
  added / removed / modified. They are tagged by a keyword radar (guidance, tariff, margin,
  pricing, AI, capex, litigation, going concern, ...) and ranked by materiality.

Percent deltas are relative changes. Margin and ratio deltas are in basis points. Missing data
shows as `n/a` (never 0) and is listed under Data Warnings.

## Earnings-call transcripts (optional)

Drop transcripts into `data/transcripts/{TICKER}/` as `.txt` or `.md` files. The newest file is
picked up automatically, or you can pass `--transcript PATH`. Transcripts are gitignored because
they are often licensed content. See `data/transcripts/README.md`.

## Claude Code workflow

The `analyze-earnings` skill (`.claude/skills/analyze-earnings/SKILL.md`) runs the whole loop:

```
/analyze-earnings AMD
/analyze-earnings AMD data/transcripts/AMD/2026-Q3-call.md
```

The skill works in these steps:

1. Runs `uv run earnings-analyzer build`.
2. Reads the bundle selectively: metrics, flags, ranked diffs, and the 8-K and transcript text.
3. Replaces each placeholder block with citation-backed analysis.
4. Verifies that no placeholder remains, that the generated tables are untouched, and that
   every number it wrote appears in the bundle.
5. Prints a short executive readout.

Project rules for Claude are in `CLAUDE.md`.

## Architecture

```
SEC EDGAR (www.sec.gov, data.sec.gov)
        |  edgartools
        v
fetcher.py --------------------> data/cache/{TICKER}/{accession}.json
  ^  (filings, XBRL statements, Risk Factors / MD&A text, 8-K release)
  |
data/transcripts/{TICKER}/  (optional)
        |  FetchResult
        v
pipeline.py --> metrics.py       (metrics, QoQ/YoY deltas, quality flags)
            --> diff_engine.py   (section diffs, keyword radar, materiality ranking)
        |  AnalysisBundle  (schemas in models.py)
        v
report_scaffold.py --> reports/{TICKER}/{date}_{form}_bundle.json
                   --> reports/{TICKER}/{date}_{form}_memo.md  (tables + 6 placeholders)
        |
        v
Claude Code skill /analyze-earnings  (reads the bundle, writes the 6 qualitative sections)
```

`cli.py` (Typer) wires it together as the `earnings-analyzer` command.

## Development

```bash
uv run pytest            # unit tests: network-free and deterministic
uv run ruff check .      # lint
uv run ruff format .     # format
```

`models.py` is the frozen contract shared by every module and the skill. Change it deliberately
and update all consumers and tests together. Do not commit `data/cache/`, `data/transcripts/`,
`reports/` or `.env`; they are gitignored.
