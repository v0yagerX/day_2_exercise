---
name: analyze-earnings
description: Builds a deterministic SEC earnings bundle for a stock ticker with the earnings-analyzer CLI (XBRL metrics, quality flags, 10-Q/10-K narrative diffs, 8-K earnings release, optional call transcript) and writes the six qualitative sections of the generated research memo from that bundle, citing every figure verbatim and never doing math. Use when the user asks to analyze a company's latest earnings, 10-Q or 10-K, compare SEC filings, audit risk-factor or MD&A changes, or write an earnings memo for a ticker.
argument-hint: "<TICKER> [transcript-path]"
allowed-tools: Bash, Read, Edit, Write, Grep, Glob
---

# Analyze Earnings

Python already did every SEC fetch, XBRL parse, metric, % / bps delta, flag and text diff.
You **read, interpret and cite** the bundle, and write the six qualitative memo sections only.

## Non-negotiable rules

1. **No mental math.** Do not produce new percentages, sums, differences, ratios, growth rates,
   annualizations, per-share figures, unit conversions or re-roundings. Copy every number
   exactly as it appears in bundle.json, the memo's tables, or the overview snippet output
   (formatted by the pipeline's own `format_value` / `format_delta`).
2. **Missing means missing.** If a figure is `null` / `n/a` or simply not in the bundle, write
   "not computed by the pipeline" (or "n/a in the bundle"). Never derive, estimate or
   back-solve it, and never treat it as 0.
3. **GAAP vs. release text.** Metrics in `financials` are GAAP XBRL values. Figures in the 8-K
   or transcript (non-GAAP, segment, rounded, guidance) may only be quoted verbatim with their
   source. Never reconcile the two arithmetically (an 8-K "gross margin was 54%" and a bundle
   `53.90%` are each cited as-is).
4. **Never invent guidance.** Quote only guidance numbers that appear in the 8-K or transcript
   text. Do not compute implied growth from a guidance midpoint, and do not compare guidance
   with actuals using arithmetic. There are no Street consensus numbers in the bundle: "beat"
   or "miss" may only refer to the company's own stated guidance as quoted in the text.
5. **Facts vs. interpretation.** Facts carry a citation. Mark interpretations explicitly
   ("Interpretation:" / "we read this as") and tag weak inferences "(low confidence)".
6. **Respect warnings.** If a warning or metric `note` affects a point, say so in that
   section. Do not paper over data gaps.
7. **Scope.** Edit only the six placeholder blocks in the memo. Never edit bundle.json, the
   memo's tables or headings, or any code.

### Citation formats

- Metric: `53.90% (bundle: financials.income[key=gross_margin].current)`,
  `+220 bps YoY (bundle: financials.income[key=gross_margin].yoy_delta)`.
  Groups are `income`, `cash_flow`, `capital_allocation`, `balance_sheet`. Fields are `current`,
  `prior_qoq`, `qoq_delta`, `prior_yoy`, `yoy_delta`.
- Flag: `(bundle: financials.quality_flags[code=fcf_conversion_low])`. Trend: `(bundle:
  financials.raw_period_table[key=revenue], Q3 2025)` or `(memo: Quarterly Trend)`.
- Diff counts: `(bundle: filing_diff.diff_counts.added)`, `(bundle: filing_diff_yoy.topic_counts.tariff)`.
- Filing text: `(10-Q filed 2026-11-04, Risk Factors, diff #2)` for `filing_diff`, or
  `(10-Q filed 2026-11-04, MD&A, YoY diff #5)` for `filing_diff_yoy`. **diff #N** is the 1-based
  rank in that list, which is the `#` column of the memo's "Top ranked diffs" table.
- Release and call: `(8-K filed YYYY-MM-DD, EX-99.1)`. Use `(8-K filed YYYY-MM-DD, body text)`
  when the warning `earnings_release_exhibit_missing` is present. Cite the call as `(transcript)`.

## Workflow

### 1. Parse arguments

`$ARGUMENTS` = `<TICKER> [transcript-path]`. Uppercase the ticker; use SEC style for share
classes (`BRK-B`). If no ticker was given, ask the user for one and stop. If a transcript path
was given and does not exist (check with Glob), ask the user for the correct path. Without a
path, the CLI auto-uses the newest `data/transcripts/<TICKER>/*.txt|*.md`, if there is one.

### 2. Build the bundle (Bash, from the repo root, the folder with `pyproject.toml`)

```bash
COLUMNS=200 uv run earnings-analyzer build <TICKER> [--transcript <PATH>]
```

- The first run downloads from SEC EDGAR and can take minutes, so use a 600000 ms Bash
  timeout. Re-runs are served from `data/cache/`. `COLUMNS=200` stops Rich wrapping paths.
- **Exit 2 with the panel "SEC EDGAR identity required"**: stop and tell the user to run
  `export EDGAR_IDENTITY="Your Name your.email@example.com"` (or `cp .env.example .env` and edit
  that line), then re-invoke `/analyze-earnings <TICKER>`. Never invent or set an identity.
- **Any other failure** ("SEC fetch failed", such as an unknown ticker or no 10-Q/10-K, or an
  unexpected error): report the message verbatim and stop. Do not guess, do not use your own
  knowledge of the company, and do not fabricate a memo. You may re-run once with `--debug`.
- Add `--form 10-K|10-Q`, `--include-amendments`, `--refresh`, `--max-diffs N`,
  `--keywords-file PATH` or `--force` only when the user asks for them.

### 3. Locate the artifacts

The summary ends with `Bundle` and `Memo` rows: `reports/<TICKER>/<STEM>_bundle.json` and
`..._memo.md`, where `<STEM>` is `<YYYY-MM-DD>_<FORM>` (filing date of the analyzed filing, such
as `2026-11-04_10-Q`). If they are unclear, run `ls -t reports/<TICKER>/*_bundle.json | head -1`.
Shell variables do not persist between Bash calls, so fill in the real paths on the
`BUNDLE=` / `MEMO=` line of every snippet below. If the Memo row says **"kept: already
contains Claude's analysis"**, run the verify snippet (step 6) first. If nothing is pending, tell
the user the memo is complete and ask before using `--force`, which discards the analysis.
Otherwise fill only the pending ids.

### 4. Read the inputs (the bundle is often 250 KB or more, so never Read it whole)

1. **Read the memo once in full** (~25 KB). It holds the formatted metric tables, flags,
   quarterly/annual trend, diff summary, data warnings and methodology, all citable. The
   placeholder blocks sit between those tables: section 1 at the top, 2 after the trend tables,
   and 3-6 after the Filing Diff Summary.
2. **Overview snippet** (metric keys, formatted values, flags, diff counts, warnings):

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" <<'EOF'
import json, sys
from earnings_analyzer.report_scaffold import format_delta as fd, format_value as fv
b = json.load(open(sys.argv[1], encoding="utf-8"))
m, f = b["metadata"], b["financials"]
print("COMPANY", m["company_name"], m["ticker"], m["form"], m["period_basis"], "| transcript:", m["transcript_path"])
for role in ("current_filing", "prior_sequential_filing", "prior_year_filing", "earnings_release_filing"):
    r = m[role]
    print(f"metadata.{role}:", r and (r["form"], r["filing_date"], r["fiscal_period_label"], r["sec_url"]))
print("PERIODS current:", f["current_period"], "| qoq:", f["prior_qoq_period"], "| yoy:", f["prior_yoy_period"])
for g in ("income", "cash_flow", "capital_allocation", "balance_sheet"):
    print(f"\n== financials.{g}  [key | current | prior_qoq | qoq_delta | prior_yoy | yoy_delta | note]")
    for x in f[g]:
        u, du = x["unit"], x["delta_unit"]
        print(" |", x["key"], "|", fv(x["current"], u), "|", fv(x["prior_qoq"], u), "|", fd(x["qoq_delta"], du),
              "|", fv(x["prior_yoy"], u), "|", fd(x["yoy_delta"], du), "|", x["note"] or "")
print("\n== financials.quality_flags")
for q in f["quality_flags"]:
    print(" |", q["code"], "|", q["status"], "|", q["severity"], "|", q["detail"])
for name in ("filing_diff", "filing_diff_yoy"):
    d = b[name]
    if d is None:
        print(f"\n== {name}: null"); continue
    print(f"\n== {name} ({d['comparison']}) prior:", d["prior_filing"] and (d["prior_filing"]["form"], d["prior_filing"]["filing_date"]))
    print("  sections_compared:", d["sections_compared"], "| missing:", d["sections_missing"])
    print("  diff_counts:", d["diff_counts"], "| before cap:", d["total_diffs_before_cap"], "| kept:", len(d["diffs"]))
    print("  topic_counts:", {k: v for k, v in d["topic_counts"].items() if v})
print("\n== warnings")
for w in b["warnings"]:
    print(f" - {w['source']}/{w['code']}: {w['message']}")
EOF
```

3. **Ranked diffs, with full paragraph text.** The arguments are the list (`filing_diff` or
   `filing_diff_yoy`), the first and last rank, and an optional change-type filter. Read at
   least ranks 1-15 of `filing_diff`, every `removed` diff (`filing_diff 1 999 removed`) and the
   top of `filing_diff_yoy` when it is not null.

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" filing_diff 1 10 <<'EOF'
import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
which, first, last = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
only = sys.argv[5] if len(sys.argv) > 5 else None  # optional: added | removed | modified
d = b[which]
if d is None:
    sys.exit(f"{which} is null in this bundle")
for rank, x in enumerate(d["diffs"], start=1):
    if not first <= rank <= last or (only and x["change_type"] != only):
        continue
    print(f"\n### {which} diff #{rank} | {x['section_name']} | {x['change_type']} | "
          f"similarity {x['similarity_score']} | materiality {x['materiality_score']} | "
          f"topics {x['flagged_topics']} | truncated={x['truncated']}")
    if x["old_text"] is not None:
        print("OLD:", x["old_text"])
    if x["new_text"] is not None:
        print("NEW:", x["new_text"])
EOF
```

4. **8-K release and transcript** (`filing_diff.earnings_release_8k_text` /
   `filing_diff.transcript_text`). The arguments are `8k` or `transcript`, then either a chunk
   number (0, 1, 2 ... of 8,000 characters) or a regex to search for. Start with a search such as
   `'outlook|guidance|expects?|capital expenditure|backlog'`, then read the surrounding chunks.
   Read a transcript's prepared remarks and Q&A chunk by chunk.

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" 8k 'outlook|guidance|expects?' <<'EOF'
import json, re, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
field = {"8k": "earnings_release_8k_text", "transcript": "transcript_text"}[sys.argv[2]]
text, arg, size = b["filing_diff"][field], sys.argv[3], 8000
if not text:
    sys.exit(f"filing_diff.{field} is null: not available in this bundle")
if arg.isdigit():
    print(f"[filing_diff.{field}: {len(text)} chars, chunk {arg}]")
    print(text[int(arg) * size:(int(arg) + 1) * size])
else:
    shown_until, hits = 0, 0
    for hit in re.finditer(arg, text, flags=re.I):
        if hit.start() < shown_until:
            continue
        hits += 1
        if hits > 20:
            print("... more matches; narrow the pattern"); break
        shown_until = hit.end() + 500
        print(f"\n--- match at char {hit.start()}:\n{text[max(hit.start() - 500, 0):shown_until]}")
EOF
```

These snippets only print and format bundle fields. Never add arithmetic on financial values to them.

### 5. Write the six sections

Use Edit on the memo, one block at a time. `old_string` is the **whole** block, both markers
included, for example:

```
<!-- CLAUDE_QUALITATIVE_SECTION id="executive_verdict" -->
_Pending: run the `analyze-earnings` Claude Code skill to write this section from the bundle._
<!-- /CLAUDE_QUALITATIVE_SECTION -->
```

`new_string` is your analysis only: no markers, and no `## ` headings of your own (use `###` or
bold text). Keep the existing `## N. Title` heading. Write in a concise analyst tone, in Markdown
bullets, with roughly 120-300 words per section.

| # | id | Heading | What to write |
|---|----|---------|---------------|
| 1 | `executive_verdict` | Executive Verdict | 3-5 bullets: thesis impact (strengthens / weakens / neutral, and why), beat/miss quality (vs. quoted company guidance only, and whether it was driven by margin, mix or one-offs), the biggest surprise (metric or disclosure), the key risk. |
| 2 | `financial_quality` | Financial Quality & Margin Drivers | Explain **why** margins, FCF and working capital moved, linking bundle deltas to drivers named in the 8-K, MD&A diffs or transcript. Cover every triggered or `insufficient_data` flag using its `detail` text, plus SBC, dilution, FCF conversion and balance-sheet changes. |
| 3 | `diff_audit` | What Changed in the Filing (Diff Audit) | Top net-new Risk Factors (`added`), quietly removed disclosures (`removed`), MD&A tone shifts (`modified`: quote old vs. new wording, each 25 words or fewer, in quotes) and radar `topic_counts` highlights. Sequential diffs first, then YoY for structural changes. |
| 4 | `kpi_guidance` | KPI & Guidance Watch | Guidance and revisions quoted verbatim, CapEx (the `capex` metric plus commentary), and KPIs management emphasized or stopped highlighting (from the 8-K, transcript or `removed` diffs). Say explicitly when there is no transcript or no 8-K. |
| 5 | `bear_bull` | Steel-Manned Bear Case vs. Bull Case | **Bear case** first: the strongest argument against owning the stock right now, in 3-4 evidence-backed points. Then the **Bull case** in 3-4 points. End with one line on what would change the verdict, with a confidence label. |
| 6 | `questions` | 3 Concrete Questions to Track Next Quarter | Exactly 3 numbered questions. Each names a metric key (for example `inventory`), flag code or disclosure (diff #N), and the answer that would support the bull or the bear case. |

### 6. Verify (re-run until clean)

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"; MEMO="reports/<TICKER>/<STEM>_memo.md"
uv run python - "$BUNDLE" "$MEMO" <<'EOF'
import re, sys
from pathlib import Path
from earnings_analyzer.models import QUALITATIVE_SECTIONS, AnalysisBundle
from earnings_analyzer.report_scaffold import find_unfilled_placeholders, render_memo
raw, memo = Path(sys.argv[1]).read_text(encoding="utf-8"), Path(sys.argv[2]).read_text(encoding="utf-8")
fresh = render_memo(AnalysisBundle.model_validate_json(raw))
print("pending ids:", find_unfilled_placeholders(memo), "| markers left:", memo.count("CLAUDE_QUALITATIVE_SECTION"))
block = r'<!-- CLAUDE_QUALITATIVE_SECTION id="[^"]+" -->.*?<!-- /CLAUDE_QUALITATIVE_SECTION -->'
for seg in re.split(block, fresh, flags=re.S):
    if seg.strip() and seg.strip() not in memo:
        line = next((x for x in seg.splitlines() if x and x not in memo), "?")
        print("GENERATED TEXT CHANGED:", line[:160])
hay = fresh + raw
num = re.compile(r"(?<![\w.,+-])[+-]?\$?\d[\d,]*(?:\.\d+)?(?:%| ?bps|x\b|[TBMK]\b)?")
for i, (sid, title) in enumerate(QUALITATIVE_SECTIONS, start=1):
    m = re.search(rf"^## {i}\. {re.escape(title)}\n(.*?)(?=^## |\Z)", memo, flags=re.M | re.S)
    body = m.group(1) if m else ""
    print(f"{sid}: {len(body.split())} words")
    for tok in sorted({t.rstrip(",") for t in num.findall(body)}):
        if re.search(r"[$%.,xTBMK]|bps", tok) and not re.search(
                r"(?<![\d.,])" + re.escape(tok) + r"(?![\d]|[.,]\d)", hay):
            print("   NOT FOUND verbatim in bundle/memo tables:", tok)
EOF
```

Done means `pending ids: []` and `markers left: 0` (`grep -c CLAUDE_QUALITATIVE_SECTION` on the
memo prints 0), and no `GENERATED TEXT CHANGED` lines: restore any table you touched. A changed
`**Generated:**` line is expected only after a re-run of `build` without `--force`. It also means
no `NOT FOUND` numbers: replace each with the exact sourced string or delete it. The number check
is a heuristic (it skips bare integers such as years, ranks and counts, and a hit only proves the
string exists somewhere in the sources), so also re-read each number against its citation.

### 7. Report back

The Edit calls already saved the memo. Print a concise terminal readout of 5-8 lines, with
every number copied verbatim from the bundle or memo:

```
<TICKER> <FORM> <fiscal period>, filed <date>. Verdict: <one line>
<metric name> <value> (<delta> YoY) · <metric name> <value> (<delta> YoY)
Flags triggered: <codes, or "none">; insufficient data: <codes, or "none">
Top filing change: <one line> (<citation>)
Watch: <the most important of the 3 questions, in a few words>
Memo: reports/<TICKER>/<STEM>_memo.md
```

## Gotchas

- 10-Q Risk Factors (Part II Item 1A) often only say "no material changes" from the 10-K, so
  few or no Risk Factors diffs is normal. Check MD&A and the YoY diff, and do not claim more than
  the text says. `sections_missing` lists sections that could not be compared.
- Amendments (10-Q/A, 10-K/A) are excluded by default (`--include-amendments`). The warning
  `current_filing_is_amendment` means the filing may only partially restate the original.
- `filing_diff_yoy` exists only for 10-Qs that have a year-ago 10-Q. For a 10-K it is null,
  because `filing_diff` is already year over year. On a 10-K (`period_basis: annual`) the
  `prior_qoq` and `qoq_delta` fields are null, so do not discuss QoQ.
- Truncation: diff paragraphs over ~1,800 characters are clipped (`truncated=true`, ending in
  " ..."). The 8-K text is capped at 60,000 characters (warning `earnings_release_truncated`) and
  long transcripts are capped too. A clipped passage is not evidence that text was removed.
- `diffs` is capped at `metadata.max_diffs` per comparison. Cite totals from `diff_counts`,
  `topic_counts` and `total_diffs_before_cap`, not from the length of the retained list.
- Re-running `build` always rewrites bundle.json but keeps a memo with any filled section.
  `--force` regenerates the memo and discards the analysis. A partly filled memo means you
  resume with the pending ids only.
- `n/a` / `null` is missing data (see the metric `note`). `$0` is a reported zero (for example,
  no buybacks this quarter). Capex, dividends and buybacks are positive cash-outflow magnitudes.
- The warning `quarterly_annual_mismatch` means some quarterly XBRL values may be YTD or
  inconsistently tagged, so caveat any claim that leans on the affected line item.
- Without a transcript (warning `transcript_not_found`), management commentary comes from the
  8-K only. Say so in sections 4 and 5 instead of speculating about the call.
