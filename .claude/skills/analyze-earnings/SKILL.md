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

1. **No mental math.** No new percentages, sums, differences, ratios, growth rates, per-share
   figures, unit conversions or re-roundings: copy every number verbatim from bundle.json, the
   memo's tables or the snippet output (the pipeline's own `format_value` / `format_delta`).
2. **Missing means missing.** A `null` / `n/a` figure, or one not in the bundle, is "not computed
   by the pipeline". Never derive, estimate or back-solve it, and never treat it as 0.
3. **GAAP vs. release text.** `financials` holds GAAP XBRL values. 8-K or transcript figures
   (non-GAAP, segment, rounded, guidance) are quoted verbatim with their source, never reconciled
   arithmetically (an 8-K "gross margin was 54%" and a bundle `53.90%` are each cited as-is).
4. **Never invent guidance.** Quote only guidance numbers that appear in the 8-K or transcript; no
   implied growth from a midpoint, no arithmetic between guidance and actuals. There is no Street
   consensus: "beat" / "miss" may only refer to the company's own quoted guidance.
5. **Facts vs. interpretation.** Facts carry a citation. Mark interpretations ("Interpretation:" /
   "we read this as") and tag weak inferences "(low confidence)".
6. **Respect warnings.** A `severity: "warning"` item (memo: Data Warnings) is a data gap: say so
   wherever it affects a point. `severity: "info"` items (memo: **Notes**) are benign context.
7. **Scope.** Edit only the six placeholder blocks in the memo. Never edit bundle.json, the memo's
   tables or headings, or any code.

### Citation formats

- Metric: `53.90% (bundle: financials.income[key=gross_margin].current)`, `+220 bps YoY (bundle:
  financials.income[key=gross_margin].yoy_delta)`. Groups: `income`, `cash_flow`,
  `capital_allocation`, `balance_sheet`; fields: `current`, `prior_qoq`, `qoq_delta`, `prior_yoy`,
  `yoy_delta`, `note`. Flag: `(bundle: financials.quality_flags[code=sbc_excessive].detail)`.
- Trend: `(bundle: financials.raw_period_table.rows[key=revenue], Q3 2025)` / `(memo: Quarterly
  Trend)`; `(bundle: financials.annual_period_table.rows[key=revenue], FY 2025)` / `(memo: Annual
  Trend)`. `annual_period_table` can be null.
- Diff counts: `(bundle: filing_diff.diff_counts.added)`, `(bundle:
  filing_diff.section_counts["Risk Factors"].removed)`, `(bundle: filing_diff_yoy.topic_counts.tariff)`.
- Filing text: `(10-Q filed 2026-11-04, Risk Factors, diff #2)` for `filing_diff`, `(10-Q filed
  2026-11-04, MD&A, YoY diff #5)` for `filing_diff_yoy`. **diff #N** is the 1-based rank in that
  list (the `#` column of the memo's "Top ranked diffs" table).
- Release: `(8-K filed YYYY-MM-DD, EX-99.1)` with the exact exhibit in
  `metadata.earnings_release_exhibit` (memo: "Earnings release text: exhibit EX-99.1; ..."); when
  it is null (warning `earnings_release_exhibit_missing`), `(8-K filed YYYY-MM-DD, body text)`.
  Call: `(transcript)`.

## Workflow

### 1. Parse arguments

`$ARGUMENTS` = `<TICKER> [transcript-path]`. Uppercase the ticker; use SEC style for share classes
(`BRK-B`). No ticker: ask for one and stop. A transcript path that does not exist (check with
Glob): ask for the correct one. Without a path the CLI uses the newest plain-text
`data/transcripts/<TICKER>/*.txt|*.md` (by modification time), if any.

### 2. Build the bundle (Bash, from the repo root, the folder with `pyproject.toml`)

```bash
uv run earnings-analyzer build <TICKER> [--transcript <PATH>]
```

The first run downloads from SEC EDGAR and can take minutes: use a 600000 ms Bash timeout.
Re-runs are served from `data/cache/`. Add `--form 10-K|10-Q`, `--include-amendments`,
`--refresh`, `--max-diffs N`, `--keywords-file PATH` or `--force` only when the user asks.

| Exit | Panel title | What to do |
|---|---|---|
| 0 | (summary table) | Continue with step 3. |
| 2 | SEC EDGAR identity required | Stop. Tell the user to run `export EDGAR_IDENTITY="Your Name your.email@example.com"` with their own details (or `cp .env.example .env` and fill in that line), then re-invoke `/analyze-earnings <TICKER>`. Blank and placeholder identities are rejected. Never invent or set one. |
| 2 | Invalid input (or a usage error) | Bad ticker or unusable transcript file. Report the message verbatim and stop; ask for a corrected ticker or path. |
| 1 | Memo was written from a different bundle | A memo with analysis exists, but this build's tables differ (other options, `--refresh`, a tool upgrade). Nothing was written. Show the listed lines and ask the user: re-run with `--force` (discards the analysis) or move the memo aside. Never choose for them; never edit the memo's tables to match. |
| 1 | SEC fetch failed, or any other error | Unknown ticker, no 10-Q/10-K (20-F/6-K foreign private issuers are unsupported) or an unexpected error. Report the message verbatim and stop. Do not guess, do not use your own knowledge of the company, never fabricate a memo. You may re-run once with `--debug`. |

### 3. Locate the artifacts

After the table, `build` prints plain, never-wrapped lines; take the paths from them:
`Bundle: reports/<TICKER>/<STEM>_bundle.json` and `Memo: reports/<TICKER>/<STEM>_memo.md`
(`<STEM>` = filing date and form, e.g. `2026-11-04_10-Q`). Shell variables do not persist: put the
real paths on the `BUNDLE=` / `MEMO=` line of every snippet below. The last line says what to do:

- `Next: ... write the qualitative sections of ...`: a fresh memo; write all six sections.
- `Next: ... fill the pending sections (<ids>) of ...`: a kept memo; fill only those ids.
- `Memo already complete; nothing to do.`: run step 6; if it is clean, tell the user the memo is
  complete. Ask before using `--force`, which discards the analysis.

### 4. Read the inputs (the bundle is often 250 KB or more, so never Read it whole)

1. **Read the memo once in full** (~25 KB): every table, flag, trend, Data Warning and Note is
   citable. Blocks: section 1 at the top, 2 after the trend tables, 3-6 after the Filing Diff
   Summary. A `**Fiscal period:** unverified (...)` header or a `**Caution:**` line: see Gotchas.
2. **Overview snippet** (metric keys, formatted values, flags, diff counts, warnings, notes):

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" <<'EOF'
import json, sys
from earnings_analyzer.report_scaffold import format_delta as fd, format_value as fv
b = json.load(open(sys.argv[1], encoding="utf-8"))
m, f = b["metadata"], b["financials"]
print({k: m[k] for k in ("company_name", "ticker", "form", "period_basis", "max_diffs", "earnings_release_exhibit",
                         "earnings_release_truncated", "transcript_path", "transcript_truncated")})
for role in ("current_filing", "prior_sequential_filing", "prior_year_filing", "earnings_release_filing"):
    r = m[role]
    print(f"metadata.{role}:", r and (r["form"], r["filing_date"], r["fiscal_period_label"], r["period_of_report"]))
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
    print("  section_counts:", d["section_counts"])
    print("  topic_counts:", {k: v for k, v in d["topic_counts"].items() if v})
for sev, title in (("warning", "warnings (data gaps: acknowledge)"), ("info", "notes (benign)")):
    print(f"\n== {title}")
    for w in (w for w in b["warnings"] if w["severity"] == sev):
        print(f" - {w['source']}/{w['code']}: {w['message']}")
EOF
```

3. **Ranked diffs with full text.** Arguments: `filing_diff` or `filing_diff_yoy`, first and last
   rank, optional change type. Read at least ranks 1-15 of `filing_diff`, every `removed` diff
   (`filing_diff 1 999 removed`) and the top of `filing_diff_yoy` when it is not null.

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" filing_diff 1 15 <<'EOF'
import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
which, first, last = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
only = sys.argv[5] if len(sys.argv) > 5 else None  # optional: added | removed | modified
d = b[which] or sys.exit(f"{which} is null in this bundle")
for rank, x in enumerate(d["diffs"], start=1):
    if not first <= rank <= last or (only and x["change_type"] != only):
        continue
    print(f"\n### {which} diff #{rank} | {x['section_name']} | {x['change_type']} | "
          f"similarity {x['similarity_score']} | materiality {x['materiality_score']} | "
          f"topics {x['flagged_topics']} | truncated={x['truncated']}")
    for side in ("old_text", "new_text"):
        if x[side] is not None:
            print(side.split("_")[0].upper() + ":", x[side])
EOF
```

4. **8-K release and transcript** (`filing_diff.earnings_release_8k_text` / `transcript_text`).
   Arguments: `8k` or `transcript`, then a chunk number (0, 1, 2 ... of 8,000 characters) or a
   regex. Search first (e.g. `'outlook|guidance|expects?|capital expenditure|backlog'`), then read
   the surrounding chunks; read a transcript's prepared remarks and Q&A chunk by chunk.

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"
uv run python - "$BUNDLE" 8k 'outlook|guidance|expects?' <<'EOF'
import json, re, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
field = {"8k": "earnings_release_8k_text", "transcript": "transcript_text"}[sys.argv[2]]
text = b["filing_diff"][field] or sys.exit(f"filing_diff.{field} is null: not available in this bundle")
arg, size = sys.argv[3], 8000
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

These snippets only print and format bundle fields. Never add arithmetic on financial values.

### 5. Write the six sections

Use Edit on the memo, one block at a time. `old_string` is the **whole** block: the
`<!-- CLAUDE_QUALITATIVE_SECTION id="..." -->` line, the `_Pending: ..._` line and
`<!-- /CLAUDE_QUALITATIVE_SECTION -->`. `new_string` is your analysis only: no markers, no `## `
headings (use `###` or bold); keep the `## N. Title` heading. Analyst tone, bullets, ~120-300 words.

| # | id | Heading | What to write |
|---|----|---------|---------------|
| 1 | `executive_verdict` | Executive Verdict | 3-5 bullets: thesis impact (strengthens / weakens / neutral, and why), beat/miss quality (vs. quoted company guidance only; margin, mix or one-offs), the biggest surprise (metric or disclosure), the key risk. |
| 2 | `financial_quality` | Financial Quality & Margin Drivers | **Why** margins, FCF and working capital moved, linking bundle deltas to drivers named in the 8-K, MD&A diffs or transcript. Cover every triggered or `insufficient_data` flag using its `detail` text, plus SBC, dilution, FCF conversion and balance-sheet changes. |
| 3 | `diff_audit` | What Changed in the Filing (Diff Audit) | Top net-new Risk Factors (`added`), removed disclosures (`removed`), MD&A tone shifts (`modified`: quote old vs. new wording, each 25 words or fewer) and radar `topic_counts` highlights. Sequential diffs first, then YoY for structural changes. |
| 4 | `kpi_guidance` | KPI & Guidance Watch | Guidance and revisions quoted verbatim, CapEx (the `capex` metric plus commentary), KPIs management emphasized or stopped highlighting (8-K, transcript or `removed` diffs). Say explicitly when there is no transcript or no 8-K. |
| 5 | `bear_bull` | Steel-Manned Bear Case vs. Bull Case | **Bear case** first: the strongest argument against owning the stock now, in 3-4 evidence-backed points. Then the **Bull case** in 3-4 points. End with one line on what would change the verdict, with a confidence label. |
| 6 | `questions` | 3 Concrete Questions to Track Next Quarter | Exactly 3 numbered questions. Each names a metric key (for example `inventory`), flag code or disclosure (diff #N), and the answer that would support the bull or the bear case. |

### 6. Verify (re-run until clean)

```bash
BUNDLE="reports/<TICKER>/<STEM>_bundle.json"; MEMO="reports/<TICKER>/<STEM>_memo.md"
uv run python - "$BUNDLE" "$MEMO" <<'EOF'
import re, sys
from pathlib import Path
from earnings_analyzer.models import QUALITATIVE_SECTIONS, AnalysisBundle
from earnings_analyzer.report_scaffold import changed_generated_lines, find_unfilled_placeholders, render_memo
raw, memo = Path(sys.argv[1]).read_text(encoding="utf-8"), Path(sys.argv[2]).read_text(encoding="utf-8")
bundle = AnalysisBundle.model_validate_json(raw)
print("pending ids:", find_unfilled_placeholders(memo), "| markers left:", memo.count("CLAUDE_QUALITATIVE_SECTION"))
for line in changed_generated_lines(memo, bundle):
    print("GENERATED TEXT CHANGED:", line[:160])
hay = render_memo(bundle) + raw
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

Done means `pending ids: []`, `markers left: 0` and no `GENERATED TEXT CHANGED` or `NOT FOUND`
lines. `GENERATED TEXT CHANGED` prints the line the bundle renders (the volatile `**Generated:**`
/ `**Tool:**` header fields are ignored): if you touched that text, restore the printed line
exactly; if not, the bundle no longer matches the memo, so stop and ask the user (`build --force`
discards the analysis, or move the memo aside). Never edit tables. `NOT FOUND`: use the exact
sourced string or delete the number. The check is a heuristic (it skips bare integers such as
years, ranks and counts; a hit only proves the string exists somewhere), so also re-read each
number against its citation.

### 7. Report back

The Edit calls saved the memo. Print a 5-8 line readout, numbers copied verbatim. `<fiscal period>`
is the memo header's; if it says `unverified`, write `unverified (period ended <date>)`.

```
<TICKER> <FORM> <fiscal period>, filed <date>. Verdict: <one line>
<metric name> <value> (<delta> YoY) · <metric name> <value> (<delta> YoY)
Flags triggered: <codes, or "none">; insufficient data: <codes, or "none">
Top filing change: <one line> (<citation>)
Watch: <the most important of the 3 questions, in a few words>
Memo: reports/<TICKER>/<STEM>_memo.md
```

## Gotchas

- **Unverified fiscal period** (`metadata.current_filing.fiscal_period_label` null, with
  `fiscal_period_label_unverified`, `statement_columns_stale`, `fiscal_period_label_inconsistent`
  or `fiscal_period_label_missing`): metrics use `financials.current_period`, the newest statement
  column, which may be an earlier period. Say so in sections 1 and 2.
- **Fiscal-Q1 10-Q:** the sequential diff is vs the Q3 10-Q (note `sequential_spans_annual_report`)
  while QoQ metrics are vs Q4. Its `removed` items may have moved to or been updated in the 10-K
  in between: do not call them quietly dropped.
- **Trivial edits:** a pair with similarity above 0.92 (typo, punctuation, "may" -> "could", a date
  roll-over) is dropped unless the edit is material: a negation, modality (could -> has) or
  direction flip, an intensity change, a 6+ content-word clause, a radar topic appearing or
  disappearing, a changed guidance/outlook figure. Such a diff keeps only the changed sentences
  plus one neighbour (" ... " joins gaps); its `similarity_score` can exceed 0.92. Below 0.35 is
  `removed` + `added`. 10-Q Risk Factors often say only "no material changes": few diffs is normal.
- **Counts:** `diffs` holds at most `metadata.max_diffs` (half the cap is shared out across the
  compared sections). Cite `diff_counts`, `section_counts` (before the cap), `topic_counts` and
  `total_diffs_before_cap`, never the list length. `sections_missing` were not compared;
  `section_size_mismatch`: that section's added/removed diffs were down-weighted;
  `duplicate_diffs_collapsed` (note): identically worded repeats are counted and listed once.
- **Truncation:** paragraphs over 1,800 characters end in " ..." (`truncated=true`). The 8-K text
  is capped at 60,000 characters, the transcript at 120,000 (`metadata.earnings_release_truncated`
  / `metadata.transcript_truncated`). A clipped passage is not a removal.
- **Transcript:** `transcript_not_found` (note): commentary comes from the 8-K only; say so in
  sections 4 and 5. `transcript_possibly_stale`: the auto-discovered file may be another quarter's
  call; never quote it without saying so. `transcript_unusable`: files were skipped.
- **Amendments** are excluded unless `--include-amendments` (then `current_filing_is_amendment`
  is a note). `amendment_partial`: the amendment lacked Risk Factors / MD&A text, so its original
  was analyzed instead or the diff is partial.
- **Statement notes:** `concept_filled_from_facts` (line items missing from the standardized
  statements filled with reported SEC company-facts values for exactly the listed periods),
  `statements_rebuilt_from_facts`, `per_share_restated` (older per-share / share counts restated
  to the latest basis, so they can differ from the originally filed figures) and
  `q4_per_share_derived`. Cite the bundle values. Q4 EPS may be null (`q4_eps_not_derivable`).
- **Splits and composition:** `possible_stock_split` nulls the `eps_diluted` / `diluted_shares`
  deltas and makes `share_dilution` `insufficient_data`: not dilution, not an EPS collapse.
  `inconsistent_composition` nulls a cash, debt or net-cash delta (unlike line items).
  `quarterly_annual_mismatch`: caveat claims that lean on the named line item.
- On a 10-K (`period_basis: annual`) `filing_diff` is already year over year, and
  `filing_diff_yoy`, `prior_qoq` and `qoq_delta` are null. `n/a` / `null` is missing; `$0` is a
  reported zero. Capex, dividends and buybacks are positive cash-outflow magnitudes.
