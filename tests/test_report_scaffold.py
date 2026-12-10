"""Workstream D: memo rendering, number formatting and artifact writing (network-free)."""

from __future__ import annotations

import json
import os
import re
import stat
import string
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from earnings_analyzer import report_scaffold as rs
from earnings_analyzer.models import (
    QUALITATIVE_CLOSE_MARKER,
    QUALITATIVE_SECTIONS,
    AnalysisBundle,
    AnalysisWarning,
    MetricValue,
    qualitative_open_marker,
)
from tests.bundle_factory import (
    CURRENT_10K,
    CURRENT_10Q,
    PRIOR_10K,
    PRIOR_10Q,
    PRIOR_YEAR_10Q,
    RELEASE_8K_Q,
    SEQUENTIAL_DIFFS,
    TRANSCRIPT_PATH,
    make_bundle,
)

SECTION_IDS = [section_id for section_id, _ in QUALITATIVE_SECTIONS]
BAD_TOKEN_RE = re.compile(r"\b(nan|NaN|None|null|inf|Infinity)\b")
REQUIRED_HEADINGS = [
    "## Source Filings",
    "## 1. Executive Verdict",
    "## Key Metrics",
    "### Growth, Margins & Profitability",
    "### Cash Flow & Earnings Quality",
    "### Dilution & Capital Return",
    "### Balance Sheet & Solvency",
    "## Automated Quality Flags",
    "## Quarterly Trend",
    "## Annual Trend",
    "## 2. Financial Quality & Margin Drivers",
    "## Filing Diff Summary",
    "## 3. What Changed in the Filing (Diff Audit)",
    "## 4. KPI & Guidance Watch",
    "## 5. Steel-Manned Bear Case vs. Bull Case",
    "## 6. 3 Concrete Questions to Track Next Quarter",
    "## Data Warnings",
    "## Appendix: Methodology",
]


@pytest.fixture(scope="module")
def bundle() -> AnalysisBundle:
    return make_bundle()


@pytest.fixture(scope="module")
def memo(bundle: AnalysisBundle) -> str:
    return rs.render_memo(bundle)


def split_cells(line: str) -> list[str]:
    """Cells of a GFM table row, honouring ``\\|`` escapes."""
    assert line.startswith("| ") and line.endswith(" |"), line
    return re.split(r"(?<!\\)\|", line[1:-1])


def tables(markdown: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def section(memo: str, heading: str) -> str:
    """Text from ``heading`` up to the next heading of the same or higher level."""
    level = heading.split(" ")[0]
    start = memo.index(heading + "\n")
    rest = memo[start + len(heading) :]
    pattern = re.compile(rf"^#{{1,{len(level)}}} ", re.M)
    match = pattern.search(rest)
    return heading + (rest[: match.start()] if match else rest)


# ---------------------------------------------------------------------------
# format_value / format_delta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (13.38e9, "USD", "$13.38B"),
        (612.0e6, "USD", "$612.0M"),
        (950_000.0, "USD", "$950K"),
        (512.0, "USD", "$512"),
        (12.5, "USD", "$12.50"),
        (0.0, "USD", "$0"),
        (-1.2e9, "USD", "-$1.20B"),
        (-3.4e6, "USD", "-$3.4M"),
        (2.5e12, "USD", "$2.50T"),
        (999.96e6, "USD", "$1.00B"),  # rounding promotes to the next scale
        (999_600.0, "USD", "$1.0M"),
        (-0.001, "USD", "$0.00"),  # no "-$0.00"
        (1.46, "USD/share", "$1.46"),
        (-0.12, "USD/share", "-$0.12"),
        (1.66e9, "shares", "1.66B"),
        (612.34e6, "shares", "612.3M"),
        (53.9, "%", "53.90%"),
        (-3.1, "%", "-3.10%"),
        (1234.5, "%", "1,234.50%"),
        (2.72, "x", "2.72x"),
        (None, "USD", "n/a"),
        (None, "%", "n/a"),
        (float("nan"), "USD", "n/a"),
        (float("inf"), "x", "n/a"),
    ],
)
def test_format_value(value: float | None, unit: str, expected: str) -> None:
    assert rs.format_value(value, unit) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (16.0, "pct", "+16.0%"),
        (-3.24, "pct", "-3.2%"),
        (1234.56, "pct", "+1,234.6%"),
        (0.0, "pct", "0.0%"),
        (-0.01, "pct", "0.0%"),
        (120.0, "bps", "+120 bps"),
        (-45.4, "bps", "-45 bps"),
        (1460.0, "bps", "+1,460 bps"),
        (0.15, "abs", "+0.15"),
        (-0.18, "abs", "-0.18"),
        (None, "pct", "n/a"),
        (None, "bps", "n/a"),
        (float("nan"), "abs", "n/a"),
    ],
)
def test_format_delta(value: float | None, unit: str, expected: str) -> None:
    assert rs.format_delta(value, unit) == expected  # type: ignore[arg-type]


def test_format_rejects_unknown_units() -> None:
    with pytest.raises(ValueError):
        rs.format_value(1.0, "EUR")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rs.format_delta(1.0, "ratio")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# render_markdown_table / excerpt
# ---------------------------------------------------------------------------


def test_markdown_table_is_valid_gfm() -> None:
    table = rs.render_markdown_table(
        ["Metric", "Value", "Note"],
        [["Revenue", "$1.00B", "a | b"], ["Margin", "53.90%", "line one\nline two\r\n  three"]],
        ["left", "right", "center"],
    )
    lines = table.splitlines()
    assert lines[0] == "| Metric | Value | Note |"
    assert lines[1] == "| :--- | ---: | :---: |"
    assert all(len(split_cells(line)) == 3 for line in lines)
    assert "a \\| b" in lines[2]
    assert lines[3].endswith("| line one line two three |")
    assert not table.endswith("\n")


def test_markdown_table_defaults_to_left_alignment_and_neutralizes_html() -> None:
    table = rs.render_markdown_table(["A"], [["<!-- CLAUDE_QUALITATIVE_SECTION x -->"], ["< 70%"]])
    lines = table.splitlines()
    assert lines[1] == "| :--- |"
    assert "<!--" not in table
    assert lines[3] == "| < 70% |"


def test_markdown_table_rejects_ragged_rows() -> None:
    with pytest.raises(ValueError, match="row 1"):
        rs.render_markdown_table(["A", "B"], [["only one"]])
    with pytest.raises(ValueError, match="align"):
        rs.render_markdown_table(["A", "B"], [["1", "2"]], ["left"])
    with pytest.raises(ValueError):
        rs.render_markdown_table([], [])


def test_excerpt_clips_to_limit_on_a_word_boundary() -> None:
    text = "word " * 200
    clipped = rs.excerpt(text)
    assert len(clipped) <= 300
    assert clipped.endswith("…")
    assert not clipped[:-1].endswith(" ")
    assert rs.excerpt("short\n\n text") == "short text"
    assert rs.excerpt(None) == ""


# ---------------------------------------------------------------------------
# render_memo
# ---------------------------------------------------------------------------


def test_memo_title_metadata_and_notice(memo: str, bundle: AnalysisBundle) -> None:
    lines = memo.splitlines()
    assert lines[0] == ("# ADVANCED MICRO DEVICES INC (AMD) — 10-Q Earnings & Filing Diff Memo")
    meta_line = lines[2]
    assert "Q3 2026" in meta_line and "2026-09-26" in meta_line
    assert "**Filed:** 2026-11-04" in meta_line
    assert "2026-11-05 14:03:07 UTC" in meta_line
    assert bundle.metadata.tool_version in meta_line
    notice = lines[4]
    assert notice.startswith("> ")
    assert "2026-11-04_10-Q_bundle.json" in notice
    assert "deterministically by Python" in notice and "Claude" in notice


def test_memo_has_all_headings_in_order(memo: str) -> None:
    positions = [memo.index(f"\n{h}\n") for h in REQUIRED_HEADINGS]
    assert positions == sorted(positions)


def test_memo_placeholder_blocks_in_qualitative_order(memo: str) -> None:
    positions = []
    for index, (section_id, title) in enumerate(QUALITATIVE_SECTIONS, start=1):
        block = (
            f"{qualitative_open_marker(section_id)}\n"
            "_Pending: run the `analyze-earnings` Claude Code skill to write this section from "
            f"the bundle._\n{QUALITATIVE_CLOSE_MARKER}"
        )
        assert memo.count(block) == 1
        heading = f"## {index}. {title}\n\n{block}"
        assert heading in memo
        positions.append(memo.index(block))
    assert positions == sorted(positions)
    assert rs.find_unfilled_placeholders(memo) == SECTION_IDS


def test_memo_has_no_missing_value_tokens_and_ends_with_newline(memo: str) -> None:
    assert BAD_TOKEN_RE.search(memo) is None
    assert memo.endswith("\n") and not memo.endswith("\n\n")
    assert "n/a" in memo  # missing values are rendered explicitly


def test_memo_is_deterministic(bundle: AnalysisBundle) -> None:
    assert rs.render_memo(bundle) == rs.render_memo(make_bundle())


def test_every_memo_table_has_consistent_columns(memo: str) -> None:
    found = tables(memo)
    assert len(found) >= 12
    for table in found:
        widths = {len(split_cells(line)) for line in table}
        assert len(widths) == 1, table[0]
        assert re.fullmatch(r"\|( :?-{3}:? \|)+", table[1]), table[1]


def test_source_filings_links(memo: str) -> None:
    sources = section(memo, "## Source Filings")
    for ref in (CURRENT_10Q, PRIOR_10Q, PRIOR_YEAR_10Q, RELEASE_8K_Q):
        assert f"[{ref.accession_number}]({ref.sec_url})" in sources
    assert CURRENT_10Q.primary_document_url is not None
    assert f"]({CURRENT_10Q.primary_document_url})" in sources
    assert f"`{TRANSCRIPT_PATH}`" in sources
    assert "| Role | Form | Period | Filed | Link |" in sources


def test_source_filings_mark_missing_comparables() -> None:
    memo = rs.render_memo(make_bundle(with_prior_year=False, with_release=False))
    sources = section(memo, "## Source Filings")
    assert "| Same quarter last year (YoY) | n/a | n/a | n/a | not found on SEC EDGAR |" in sources
    assert "| Earnings release (8-K) | n/a | n/a | n/a | not found on SEC EDGAR |" in sources


def test_key_metrics_quarterly_columns_and_values(memo: str) -> None:
    metrics = section(memo, "## Key Metrics")
    header = "| Metric | Q3 2026 | Q2 2026 | QoQ Δ | Q3 2025 | YoY Δ | Note |"
    assert metrics.count(header) == 4
    assert "| Revenue | $10.85B | $9.92B | +9.4% | $9.25B | +17.3% |  |" in metrics
    assert "| Gross Margin | 54.00% | 53.02% | +98 bps | 52.00% | +200 bps |" in metrics
    assert "| Current Ratio | 2.31x | n/a | n/a | 2.49x | -0.18 |" in metrics
    assert "| Dividends Paid | n/a | n/a | n/a | n/a | n/a |" in metrics
    assert "| Diluted Weighted Avg. Shares | 1.65B | 1.64B | +0.4% | n/a | n/a |" in metrics
    row_count = sum(
        1 for line in metrics.splitlines() if line.startswith("| ") and "---" not in line
    )
    assert row_count == 25 + 4  # every catalog metric + one header per group


def test_annual_memo_drops_qoq_columns() -> None:
    bundle = make_bundle("10-K")
    memo = rs.render_memo(bundle)
    metrics = section(memo, "## Key Metrics")
    assert "QoQ" not in metrics
    assert metrics.count("| Metric | FY 2025 | FY 2024 | YoY Δ | Note |") == 4
    for table in tables(metrics):
        assert {len(split_cells(line)) for line in table} == {5}
    assert memo.splitlines()[0].endswith("— 10-K Earnings & Filing Diff Memo")
    sources = section(memo, "## Source Filings")
    assert "Same quarter last year" not in sources
    assert "Prior fiscal year (sequential)" in sources
    assert f"({CURRENT_10K.sec_url})" in sources and f"({PRIOR_10K.sec_url})" in sources
    assert "### Year-over-Year" not in memo
    assert "### Sequential: FY 2025 vs FY 2024" in memo
    assert BAD_TOKEN_RE.search(memo) is None
    assert rs.find_unfilled_placeholders(memo) == SECTION_IDS


def test_quality_flags_table_keeps_model_order(memo: str, bundle: AnalysisBundle) -> None:
    flags = section(memo, "## Automated Quality Flags")
    assert (
        "**1 of 5 checks triggered** (`ar_outpacing_revenue`); 1 with insufficient data." in flags
    )
    rows = [line for line in tables(flags)[0][2:]]
    codes = [re.search(r"\(`(\w+)`\)", row).group(1) for row in rows]  # type: ignore[union-attr]
    assert codes == [f.code for f in bundle.financials.quality_flags]
    statuses = [split_cells(row)[1].strip() for row in rows]
    assert statuses == ["TRIGGERED", "clear", "clear", "insufficient data", "clear"]
    assert "| +2,995 bps | > 500 bps |" in flags
    assert "| 137.93% | < 70.00% |" in flags
    assert "| insufficient data | n/a | > 2.00% |" in flags


def test_period_trend_tables(memo: str) -> None:
    quarterly = section(memo, "## Quarterly Trend")
    assert (
        "| Metric | Q3 2026 | Q2 2026 | Q1 2026 | Q4 2025 | Q3 2025 | Q2 2025 | Q1 2025 | Q4 2024 |"
        in quarterly
    )
    assert "| Revenue | $10.85B | $9.92B |" in quarterly
    annual = section(memo, "## Annual Trend")
    assert "| Metric | FY 2025 | FY 2024 | FY 2023 |" in annual


def test_annual_trend_omitted_when_absent() -> None:
    bundle = make_bundle()
    bundle = bundle.model_copy(
        update={"financials": bundle.financials.model_copy(update={"annual_period_table": None})}
    )
    memo = rs.render_memo(bundle)
    assert "## Annual Trend" not in memo
    assert "## Quarterly Trend" in memo


def test_filing_diff_summary_sequential_and_yoy(memo: str) -> None:
    diff = section(memo, "## Filing Diff Summary")
    assert "### Sequential: Q3 2026 vs Q2 2026" in diff
    assert "### Year-over-Year: Q3 2026 vs Q3 2025" in diff
    assert f"({PRIOR_10Q.sec_url})" in diff and f"({PRIOR_YEAR_10Q.sec_url})" in diff
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    # exact per-section counts before the cap (section_counts) + retained per section
    assert "| Section | Added | Removed | Modified | Retained |" in sequential
    assert "| Risk Factors | 4 | 2 | 2 | 6 |" in sequential
    assert "| MD&A | 2 | 2 | 5 | 6 |" in sequential
    assert "| Total | 6 | 4 | 7 | 12 |" in sequential
    assert "(retained)" not in sequential
    assert "count every change before the cap; Retained = diffs kept in the bundle" in sequential
    assert "Diffs: 17 before cap, 12 retained." in sequential
    assert "8-K earnings release text: included in the bundle" in sequential
    yoy = section(memo, "### Year-over-Year: Q3 2026 vs Q3 2025")
    assert "| Risk Factors | 0 | 1 | 1 | 2 |" in yoy
    assert "| MD&A | 2 | 0 | 0 | 2 |" in yoy
    assert "| Total | 2 | 1 | 1 | 4 |" in yoy
    assert "8-K earnings release text" not in yoy


def test_diff_counts_fall_back_to_retained_rows_without_section_counts() -> None:
    bundle = make_bundle()
    legacy = bundle.filing_diff.model_copy(update={"section_counts": {}})
    memo = rs.render_memo(bundle.model_copy(update={"filing_diff": legacy}))
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    assert "| Section | Added | Removed | Modified |" in sequential
    assert "| Risk Factors (retained) | 3 | 2 | 1 |" in sequential
    assert "| MD&A (retained) | 2 | 1 | 3 |" in sequential
    assert "| All sections, before cap | 6 | 4 | 7 |" in sequential
    assert "Retained |" not in sequential


def test_section_counts_list_sections_outside_sections_compared() -> None:
    bundle = make_bundle()
    counts = {**bundle.filing_diff.section_counts, "Legal Proceedings": {"added": 1}}
    diff = bundle.filing_diff.model_copy(update={"section_counts": counts})
    memo = rs.render_memo(bundle.model_copy(update={"filing_diff": diff}))
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    assert "| Legal Proceedings | 1 | n/a | n/a | 0 |" in sequential  # missing keys -> n/a
    rows = [r for r in tables(sequential)[0][2:]]
    assert [split_cells(r)[0].strip() for r in rows] == [
        "Risk Factors",
        "MD&A",
        "Legal Proceedings",
        "Total",
    ]


def test_radar_table_sorted_desc_without_zero_topics(memo: str) -> None:
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    radar = next(t for t in tables(sequential) if t[0].startswith("| Radar topic"))
    counts = [int(split_cells(row)[1]) for row in radar[2:]]
    assert counts == sorted(counts, reverse=True)
    assert 0 not in counts
    assert split_cells(radar[2])[0].strip() == "AI"
    assert "| liquidity |" not in sequential


def test_top_ranked_diffs_capped_at_ten_with_excerpts(memo: str) -> None:
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    top = next(t for t in tables(sequential) if t[0].startswith("| # |"))
    assert top[0] == "| # | Section | Change | Similarity | Topics | Excerpt |"
    assert len(top) == 2 + 10
    assert [split_cells(r)[0].strip() for r in top[2:]] == [str(i) for i in range(1, 11)]
    assert "ELEVENTH-RANKED" not in memo and "TWELFTH-RANKED" not in memo
    assert "Top 10 of 12 retained diffs" in sequential
    # the truncated, ~1,800-char paragraph is excerpted and marked
    truncated_row = top[4]
    assert "modified †" in truncated_row
    excerpt_cell = split_cells(truncated_row)[5].strip()
    assert len(excerpt_cell) <= 300 and excerpt_cell.endswith("…")
    assert "† Paragraph text was clipped for size in the bundle." in sequential
    # pipes / newlines inside paragraph text are escaped / collapsed
    assert "55% \\| subject to export-license timing" in top[3]
    # removed paragraphs quote the old text; similarity only for modified
    removed = split_cells(top[5])
    assert removed[2].strip() == "removed" and removed[3].strip() == "—"
    assert SEQUENTIAL_DIFFS[3].old_text is not None
    assert removed[5].strip() == SEQUENTIAL_DIFFS[3].old_text
    assert split_cells(top[3])[3].strip() == "0.71"


def test_diff_without_prior_filing() -> None:
    bundle = make_bundle()
    no_prior = bundle.filing_diff.model_copy(
        update={"prior_filing": None, "diffs": [], "total_diffs_before_cap": 0}
    )
    memo = rs.render_memo(bundle.model_copy(update={"filing_diff": no_prior}))
    sequential = section(memo, "### Sequential")
    assert "none found, so no narrative diff was produced" in sequential
    assert "| Section |" not in sequential


def test_data_warnings_bullets_and_empty_case(memo: str) -> None:
    warnings = section(memo, "## Data Warnings")
    gaps, _, notes = warnings.partition("**Notes**")
    bullets = [line for line in gaps.splitlines() if line.startswith("- ")]
    assert len(bullets) == 2  # severity == "warning" only
    assert bullets[0].startswith("- **fetcher/fiscal_period_label_unverified**: ")
    assert "41 paragraphs vs 3 in the prior filing (prior 10-Q" in bullets[1]  # newline collapsed
    # the benign info item (no dividends) is a separate, short note
    assert notes.startswith(" (informational, no data gap):")
    note_bullets = [line for line in notes.splitlines() if line.startswith("- ")]
    assert note_bullets == [
        "- **metrics/missing_line_item**: Dividends paid not reported for Q3 2026, Q2 2026, "
        "Q3 2025; shown as n/a."
    ]
    empty = rs.render_memo(make_bundle(with_warnings=False))
    assert section(empty, "## Data Warnings").strip().endswith("None.")


def test_data_warnings_group_repeated_info_notes() -> None:
    cache_notes = [
        AnalysisWarning(
            source="fetcher",
            code="cache_write_failed",
            message=f"Could not write cache file /proc/nocache/AMD/{n}.json: read-only.",
            severity="info",
        )
        for n in range(4)
    ]
    no_transcript = AnalysisWarning(
        source="fetcher",
        code="transcript_not_found",
        message="No transcript supplied.",
        severity="info",
    )
    bundle = make_bundle(with_warnings=False)
    memo = rs.render_memo(bundle.model_copy(update={"warnings": [*cache_notes, no_transcript]}))
    warnings = section(memo, "## Data Warnings")
    assert warnings.startswith("## Data Warnings\n\nNone.\n\n**Notes**")  # no data gaps
    bullets = [line for line in warnings.splitlines() if line.startswith("- ")]
    assert bullets == [
        "- **fetcher/cache_write_failed**: Could not write cache file /proc/nocache/AMD/0.json: "
        "read-only. (and 3 more like this in the bundle's warnings)",
        "- **fetcher/transcript_not_found**: No transcript supplied.",
    ]


def test_methodology_uses_model_thresholds(memo: str) -> None:
    appendix = section(memo, "## Appendix: Methodology")
    assert "Operating Cash Flow - CapEx" in appendix
    assert "> 500 bps" in appendix
    assert "< 70%" in appendix
    assert "> 2%" in appendix
    assert "> 15% of revenue or > 50% of FCF" in appendix
    assert "(bps)" in appendix and "+120 bps" in appendix


def test_methodology_describes_material_small_edits(memo: str) -> None:
    """Pairs above 0.92 are not simply 'ignored': material small edits are kept (DIF-1)."""
    appendix = " ".join(section(memo, "## Appendix: Methodology").split())
    assert "between 0.35 and 0.92 is `modified`" in appendix
    assert "above 0.92 is ignored as a trivial edit" in appendix
    assert "unless it contains a material small edit" in appendix
    assert "negation" in appendix and "changed sentences" in appendix
    assert "higher is ignored as trivial." not in appendix


# ---------------------------------------------------------------------------
# JSON + files
# ---------------------------------------------------------------------------


def test_bundle_json_round_trip_without_nan(bundle: AnalysisBundle) -> None:
    text = rs.bundle_to_json(bundle)
    assert AnalysisBundle.model_validate_json(text) == bundle
    assert "NaN" not in text and "Infinity" not in text
    assert text.startswith("{\n  ")  # indent=2
    json.loads(text)


def test_bundle_json_serializes_coerced_nan_as_null() -> None:
    bundle = make_bundle()
    metric = MetricValue(
        key="revenue",
        name="Revenue",
        current=float("nan"),
        prior_qoq=float("inf"),
        unit="USD",
        delta_unit="pct",
    )
    assert metric.current is None and metric.prior_qoq is None
    financials = bundle.financials.model_copy(update={"income": [metric]})
    text = rs.bundle_to_json(bundle.model_copy(update={"financials": financials}))
    assert '"current": null' in text and "NaN" not in text


def test_artifact_stem() -> None:
    assert rs.artifact_stem(make_bundle()) == "2026-11-04_10-Q"
    assert rs.artifact_stem(make_bundle("10-K")) == "2026-02-04_10-K"
    bundle = make_bundle()
    amended = bundle.metadata.current_filing.model_copy(update={"form": "10-Q/A"})
    meta = bundle.metadata.model_copy(update={"current_filing": amended, "form": "10-Q/A"})
    assert rs.artifact_stem(bundle.model_copy(update={"metadata": meta})) == "2026-11-04_10-Q-A"


def test_write_artifacts_paths_and_contents(tmp_path: Path, bundle: AnalysisBundle) -> None:
    artifacts = rs.write_artifacts(bundle, tmp_path)
    assert artifacts.bundle_path == tmp_path / "AMD" / "2026-11-04_10-Q_bundle.json"
    assert artifacts.memo_path == tmp_path / "AMD" / "2026-11-04_10-Q_memo.md"
    assert artifacts == rs.artifact_paths(bundle, tmp_path)
    loaded = AnalysisBundle.model_validate_json(artifacts.bundle_path.read_text(encoding="utf-8"))
    assert loaded == bundle
    assert artifacts.memo_path.read_text(encoding="utf-8") == rs.render_memo(bundle)
    leftovers = [p.name for p in (tmp_path / "AMD").iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_write_artifacts_creates_nested_out_dir(tmp_path: Path, bundle: AnalysisBundle) -> None:
    artifacts = rs.write_artifacts(bundle, tmp_path / "a" / "b")
    assert artifacts.memo_path.is_file() and artifacts.bundle_path.is_file()


def _fill_section(memo: str, section_id: str, text: str) -> str:
    block = rs.placeholder_block(section_id)
    assert block in memo
    return memo.replace(block, text)


def _fill_all(memo: str) -> str:
    for section_id in SECTION_IDS:
        memo = _fill_section(memo, section_id, f"- Analysis for {section_id} citing (diff #7).")
    return memo


def _with_meta(bundle: AnalysisBundle, **update: object) -> AnalysisBundle:
    return bundle.model_copy(update={"metadata": bundle.metadata.model_copy(update=update)})


def test_write_artifacts_keeps_filled_memo_and_its_bundle_on_same_input_rebuild(
    tmp_path: Path, bundle: AnalysisBundle
) -> None:
    artifacts = rs.write_artifacts(bundle, tmp_path)
    assert artifacts.memo_preserved is False
    filled = _fill_section(
        artifacts.memo_path.read_text(encoding="utf-8"),
        "executive_verdict",
        "**Verdict:** Strong quarter; receivables need watching.",
    )
    artifacts.memo_path.write_text(filled, encoding="utf-8")
    assert rs.memo_has_analysis(artifacts.memo_path)
    bundle_bytes = artifacts.bundle_path.read_bytes()

    # Same inputs, later run: only the volatile header fields differ.
    rerun = _with_meta(
        bundle, generated_at=datetime(2026, 11, 6, 9, 0, tzinfo=UTC), tool_version="9.9.9"
    )
    result = rs.write_artifacts(rerun, tmp_path)
    assert result.memo_preserved is True
    assert (result.bundle_path, result.memo_path) == (artifacts.bundle_path, artifacts.memo_path)
    assert artifacts.memo_path.read_text(encoding="utf-8") == filled  # untouched
    assert artifacts.bundle_path.read_bytes() == bundle_bytes  # the memo's own bundle is kept

    forced = rs.write_artifacts(rerun, tmp_path, force=True)
    assert forced.memo_preserved is False
    assert artifacts.memo_path.read_text(encoding="utf-8") == rs.render_memo(rerun)
    assert AnalysisBundle.model_validate_json(artifacts.bundle_path.read_text("utf-8")) == rerun


def test_write_artifacts_refuses_to_desync_filled_memo_from_new_bundle(
    tmp_path: Path, bundle: AnalysisBundle
) -> None:
    """RPT-2: a rebuild with --max-diffs 5 must not rewrite the bundle under a filled memo."""
    artifacts = rs.write_artifacts(bundle, tmp_path)
    filled = _fill_all(artifacts.memo_path.read_text(encoding="utf-8"))
    artifacts.memo_path.write_text(filled, encoding="utf-8")
    bundle_bytes = artifacts.bundle_path.read_bytes()

    capped = bundle.model_copy(
        update={
            "metadata": bundle.metadata.model_copy(update={"max_diffs": 5}),
            "filing_diff": bundle.filing_diff.model_copy(
                update={"diffs": bundle.filing_diff.diffs[:5]}
            ),
        }
    )
    with pytest.raises(rs.StaleMemoError) as excinfo:
        rs.write_artifacts(capped, tmp_path)
    error = excinfo.value
    assert error.memo_path == artifacts.memo_path
    assert any("17 before cap, 5 retained" in line for line in error.changed_lines)
    assert any("capped at 5 per comparison" in line for line in error.changed_lines)
    assert all("Generated:" not in line for line in error.changed_lines)
    assert "None" not in str(error) and "Traceback" not in str(error)
    assert artifacts.bundle_path.read_bytes() == bundle_bytes  # nothing written
    assert artifacts.memo_path.read_text(encoding="utf-8") == filled

    rs.write_artifacts(capped, tmp_path, force=True)  # the explicit way out
    assert artifacts.memo_path.read_text(encoding="utf-8") == rs.render_memo(capped)


def test_write_artifacts_writes_new_bundle_when_memo_matches_it(
    tmp_path: Path, bundle: AnalysisBundle
) -> None:
    """The memo matches the rebuilt bundle but the bundle file is gone (or differs): write it."""
    artifacts = rs.write_artifacts(bundle, tmp_path)
    filled = _fill_all(artifacts.memo_path.read_text(encoding="utf-8"))
    artifacts.memo_path.write_text(filled, encoding="utf-8")
    artifacts.bundle_path.unlink()
    result = rs.write_artifacts(bundle, tmp_path)
    assert result.memo_preserved is True
    assert AnalysisBundle.model_validate_json(artifacts.bundle_path.read_text("utf-8")) == bundle
    assert artifacts.memo_path.read_text(encoding="utf-8") == filled

    # A bundle on disk that the memo was NOT written from is replaced by the matching one.
    other = _with_meta(bundle, max_diffs=99)
    artifacts.bundle_path.write_text(rs.bundle_to_json(other), encoding="utf-8")
    rs.write_artifacts(bundle, tmp_path)
    assert AnalysisBundle.model_validate_json(artifacts.bundle_path.read_text("utf-8")) == bundle


def test_write_artifacts_tolerates_unreadable_previous_bundle(
    tmp_path: Path, bundle: AnalysisBundle
) -> None:
    artifacts = rs.write_artifacts(bundle, tmp_path)
    filled = _fill_all(artifacts.memo_path.read_text(encoding="utf-8"))
    artifacts.memo_path.write_text(filled, encoding="utf-8")
    artifacts.bundle_path.write_text("{not json", encoding="utf-8")
    assert rs.write_artifacts(bundle, tmp_path).memo_preserved is True
    assert AnalysisBundle.model_validate_json(artifacts.bundle_path.read_text("utf-8")) == bundle
    artifacts.bundle_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(rs.StaleMemoError):
        rs.write_artifacts(_with_meta(bundle, max_diffs=5), tmp_path)
    assert artifacts.bundle_path.read_text(encoding="utf-8") == "{not json"


def test_write_artifacts_keeps_memo_after_format_only_tool_upgrade(
    tmp_path: Path, bundle: AnalysisBundle
) -> None:
    """Old code rendered the memo differently, but the bundle data is unchanged: keep both."""
    artifacts = rs.write_artifacts(bundle, tmp_path)
    old_style = artifacts.memo_path.read_text(encoding="utf-8").replace(
        "| Prior 10-Q (sequential) |", "| Prior quarter (sequential) |"
    )
    artifacts.memo_path.write_text(_fill_all(old_style), encoding="utf-8")
    bundle_bytes = artifacts.bundle_path.read_bytes()
    assert rs.write_artifacts(bundle, tmp_path).memo_preserved is True
    assert artifacts.bundle_path.read_bytes() == bundle_bytes


def test_generated_segments_and_changed_lines(bundle: AnalysisBundle) -> None:
    memo = rs.render_memo(bundle)
    segments = rs.generated_segments(memo)
    assert len(segments) == len(SECTION_IDS) + 1  # text around the six blocks
    assert segments[0].startswith("# ADVANCED MICRO DEVICES INC (AMD)")
    assert segments[0].endswith("## 1. Executive Verdict")
    assert segments[3] == "## 4. KPI & Guidance Watch"
    assert segments[-1].startswith("## Data Warnings")
    assert all("CLAUDE_QUALITATIVE_SECTION" not in s for s in segments)
    assert all("**Generated:**" not in s and "**Tool:**" not in s for s in segments)
    later = _with_meta(bundle, generated_at=datetime(2027, 1, 1, tzinfo=UTC))
    assert rs.generated_segments(rs.render_memo(later)) == segments
    # filled or pending, a memo rendered from the same bundle has no changed lines
    assert rs.changed_generated_lines(memo, bundle) == []
    assert rs.changed_generated_lines(_fill_all(memo), later) == []
    capped = _with_meta(bundle, max_diffs=5)
    changed = rs.changed_generated_lines(_fill_all(memo), capped)
    assert len(changed) == 1 and "capped at 5 per comparison" in changed[0]


def test_write_artifacts_regenerates_pristine_memo(tmp_path: Path, bundle: AnalysisBundle) -> None:
    artifacts = rs.write_artifacts(bundle, tmp_path)
    artifacts.memo_path.write_text("stale\n" + rs.render_memo(bundle), encoding="utf-8")
    assert not rs.memo_has_analysis(artifacts.memo_path)
    rs.write_artifacts(bundle, tmp_path)
    assert artifacts.memo_path.read_text(encoding="utf-8") == rs.render_memo(bundle)


def test_write_artifacts_rejects_unsafe_ticker(tmp_path: Path, bundle: AnalysisBundle) -> None:
    meta = bundle.metadata.model_copy(update={"ticker": ".."})
    with pytest.raises(ValueError):
        rs.write_artifacts(bundle.model_copy(update={"metadata": meta}), tmp_path)


# ---------------------------------------------------------------------------
# find_unfilled_placeholders / memo_has_analysis
# ---------------------------------------------------------------------------


def test_find_unfilled_placeholders(memo: str) -> None:
    assert rs.find_unfilled_placeholders(memo) == SECTION_IDS
    partly = _fill_section(memo, "diff_audit", "The Risk Factors section added export controls.")
    assert rs.find_unfilled_placeholders(partly) == [i for i in SECTION_IDS if i != "diff_audit"]
    # analysis written *inside* the markers also counts as filled
    inside = memo.replace(
        f"{qualitative_open_marker('questions')}\n{rs.PENDING_TEXT}",
        f"{qualitative_open_marker('questions')}\n1. Will MI350 export licenses be granted?",
    )
    assert "questions" not in rs.find_unfilled_placeholders(inside)
    finished = memo
    for section_id in SECTION_IDS:
        finished = _fill_section(finished, section_id, f"Analysis for {section_id}.")
    assert rs.find_unfilled_placeholders(finished) == []
    assert rs.find_unfilled_placeholders("") == []
    # an open marker without its close marker is not a pending block
    broken = memo.replace(QUALITATIVE_CLOSE_MARKER, "", 1)
    assert "executive_verdict" not in rs.find_unfilled_placeholders(broken)


def test_memo_has_analysis(tmp_path: Path, memo: str) -> None:
    path = tmp_path / "memo.md"
    assert not rs.memo_has_analysis(path)  # missing
    path.write_text(memo, encoding="utf-8")
    assert not rs.memo_has_analysis(path)  # pristine
    path.write_text("   \n", encoding="utf-8")
    assert not rs.memo_has_analysis(path)  # blank
    path.write_text("# Finished memo without any markers\n", encoding="utf-8")
    assert rs.memo_has_analysis(path)


# ---------------------------------------------------------------------------
# Fiscal period header (RPT-1)
# ---------------------------------------------------------------------------


def _unlabeled(bundle: AnalysisBundle, *, column: str | None) -> AnalysisBundle:
    """UROY-like: the filing (period ended 2026-10-31) has no verified label and metrics fell
    back to an older statement column."""
    current = bundle.metadata.current_filing.model_copy(
        update={"fiscal_period_label": None, "period_of_report": date(2026, 10, 31)}
    )
    financials = bundle.financials.model_copy(update={"current_period": column})
    return bundle.model_copy(
        update={
            "metadata": bundle.metadata.model_copy(update={"current_filing": current}),
            "financials": financials,
        }
    )


def test_header_never_pairs_fallback_column_with_filing_period_end() -> None:
    bundle = _unlabeled(make_bundle(), column="Q1 2027")
    memo = rs.render_memo(bundle)
    meta_line = memo.splitlines()[2]
    assert meta_line.startswith(
        "**Fiscal period:** unverified (period ended 2026-10-31; metrics use statement column "
        "Q1 2027, see Data Warnings) · **Filed:** 2026-11-04"
    )
    assert "Q1 2027 (period ended 2026-10-31)" not in memo
    metrics = section(memo, "## Key Metrics")
    assert (
        "**Caution:** the filing's fiscal period could not be verified against the statement "
        "columns, so these figures are for statement column Q1 2027, the newest available"
    ) in metrics
    assert BAD_TOKEN_RE.search(memo) is None


def test_header_without_label_or_metrics_column() -> None:
    memo = rs.render_memo(_unlabeled(make_bundle(), column=None))
    assert memo.splitlines()[2].startswith("**Fiscal period:** n/a (period ended 2026-10-31) · ")
    assert "**Caution:**" not in memo


def test_key_metrics_caution_when_column_differs_from_label() -> None:
    bundle = make_bundle()
    financials = bundle.financials.model_copy(update={"current_period": "Q2 2026"})
    memo = rs.render_memo(bundle.model_copy(update={"financials": financials}))
    assert memo.splitlines()[2].startswith("**Fiscal period:** Q3 2026 (period ended 2026-09-26)")
    assert (
        "**Caution:** these figures are for statement column Q2 2026, not the filing's fiscal "
        "period Q3 2026 (see Data Warnings)."
    ) in section(memo, "## Key Metrics")


def test_verified_label_has_no_caution(memo: str) -> None:
    assert "**Caution:**" not in memo
    assert rs.metrics_period_caveat(make_bundle()) is None


# ---------------------------------------------------------------------------
# Source filings: exhibit, truncation, sequential comparator (FET-8 / metadata)
# ---------------------------------------------------------------------------


def test_source_filings_show_release_exhibit_and_text_status(memo: str) -> None:
    sources = section(memo, "## Source Filings")
    assert "| Prior 10-Q (sequential) | 10-Q | Q2 2026 (ended 2026-06-27) |" in sources
    assert "Prior quarter (sequential)" not in sources
    assert "- Earnings release text: exhibit EX-99.1; complete (119 characters in the bundle)." in (
        sources
    )
    assert "- Call transcript text: complete (83 characters in the bundle)." in sources
    assert "two quarters back" not in memo


def test_source_filings_mark_truncated_texts_and_body_fallback() -> None:
    bundle = make_bundle()
    meta = bundle.metadata.model_copy(
        update={
            "earnings_release_exhibit": None,
            "earnings_release_truncated": True,
            "transcript_truncated": True,
        }
    )
    body = AnalysisWarning(
        source="fetcher",
        code="earnings_release_exhibit_missing",
        message="No EX-99 exhibit found; the 8-K body text is used.",
    )
    memo = rs.render_memo(
        bundle.model_copy(update={"metadata": meta, "warnings": [*bundle.warnings, body]})
    )
    sources = section(memo, "## Source Filings")
    assert (
        "- Earnings release text: the 8-K body (no EX-99 exhibit found); truncated for size "
        "(119 characters in the bundle)."
    ) in sources
    assert "- Call transcript text: truncated for size (83 characters in the bundle)." in sources
    sequential = section(memo, "### Sequential: Q3 2026 vs Q2 2026")
    assert (
        "8-K earnings release text: included in the bundle (119 characters; truncated for "
        "size). Call transcript: included in the bundle (83 characters; truncated for size)."
    ) in sequential
    # a bundle from before the exhibit was recorded says so instead of guessing
    legacy = rs.render_memo(bundle.model_copy(update={"metadata": meta}))
    assert "- Earnings release text: source exhibit not recorded;" in legacy


def test_source_filings_without_release_or_transcript_have_no_text_notes() -> None:
    memo = rs.render_memo(make_bundle(with_release=False, with_transcript=False))
    sources = section(memo, "## Source Filings")
    assert "Earnings release text:" not in sources and "Call transcript text:" not in sources
    assert "8-K earnings release text: not available. Call transcript: not provided." in memo


def _q1_after_q3(bundle: AnalysisBundle) -> AnalysisBundle:
    """MSFT-like fiscal Q1 10-Q whose sequential comparator is the Q3 10-Q."""
    current = bundle.metadata.current_filing.model_copy(
        update={"fiscal_period_label": "Q1 2027", "period_of_report": date(2026, 9, 30)}
    )
    prior = PRIOR_10Q.model_copy(
        update={
            "fiscal_period_label": "Q3 2026",
            "period_of_report": date(2026, 3, 31),
            "filing_date": date(2026, 4, 29),
        }
    )
    meta = bundle.metadata.model_copy(
        update={"current_filing": current, "prior_sequential_filing": prior}
    )
    return bundle.model_copy(update={"metadata": meta})


def test_sequential_comparator_two_quarters_back_is_explained() -> None:
    bundle = _q1_after_q3(make_bundle())
    assert rs.sequential_spans_annual_report(bundle)
    memo = rs.render_memo(bundle)
    sources = section(memo, "## Source Filings")
    assert "| Prior 10-Q (sequential) | 10-Q | Q3 2026 (ended 2026-03-31) |" in sources
    note = (
        "The sequential comparator is the prior 10-Q (Q3 2026, ended 2026-03-31), two quarters "
        "back: the annual report (10-K) filed in between is not diffed, so `removed` paragraphs "
        "may have moved into the 10-K or been updated there"
    )
    assert f"- {note}" in sources
    assert f"**Note:** {note}" in section(memo, "## Filing Diff Summary")


def test_sequential_spans_annual_report_from_fetcher_warning() -> None:
    bundle = make_bundle()
    assert not rs.sequential_spans_annual_report(bundle)
    spans = AnalysisWarning(
        source="fetcher",
        code="sequential_spans_annual_report",
        message="The sequential narrative diff compares against the 10-Q two quarters back.",
        severity="info",
    )
    flagged = bundle.model_copy(update={"warnings": [*bundle.warnings, spans]})
    assert rs.sequential_spans_annual_report(flagged)
    assert "two quarters back: the annual report (10-K)" in rs.render_memo(flagged)
    assert not rs.sequential_spans_annual_report(make_bundle("10-K"))


# ---------------------------------------------------------------------------
# Escaping, paths and file permissions (RPT-5 / RPT-6)
# ---------------------------------------------------------------------------


def _cells_python_markdown(line: str) -> list[str]:
    """Python-Markdown's splitter: consume ``\\x`` escape pairs, split on bare ``|``."""
    cells, current, i = [], "", 0
    body = line.strip()[1:-1]
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            current += body[i : i + 2]
            i += 2
            continue
        if body[i] == "|":
            cells.append(current)
            current = ""
        else:
            current += body[i]
        i += 1
    return [*cells, current]


def _cells_cmark_gfm(line: str) -> list[str]:
    """cmark-gfm's splitter: only ``\\|`` is an escaped pipe; other backslashes are text."""
    cells, current, i = [], "", 0
    body = line.strip()[1:-1]
    while i < len(body):
        if body.startswith("\\|", i):
            current += "\\|"
            i += 2
            continue
        if body[i] == "|":
            cells.append(current)
            current = ""
        else:
            current += body[i]
        i += 1
    return [*cells, current]


def _visible(cell: str) -> str:
    """Rendered text of a cell: ``\\|`` -> ``|`` (table pass), then CommonMark backslash
    escapes (only before ASCII punctuation, e.g. ``\\\\`` -> ``\\``)."""
    punctuation = re.escape(string.punctuation)
    return re.sub(rf"\\([{punctuation}])", r"\1", cell.replace("\\|", "|")).strip()


@pytest.mark.parametrize(
    ("text", "visible"),
    [
        (r"see the table A \| B here", r"see the table A \| B here"),
        ("a | b", "a | b"),
        (r"double \\| pipe", r"double \\| pipe"),
        (r"C:\path\file", r"C:\path\file"),
    ],
)
def test_cell_escaping_is_renderer_independent(text: str, visible: str) -> None:
    row = rs.render_markdown_table(["a", "b"], [[text, "z"]]).splitlines()[2]
    for splitter in (_cells_python_markdown, _cells_cmark_gfm):
        cells = splitter(row)
        assert len(cells) == 2, (splitter.__name__, row)
        assert _visible(cells[0]) == visible
        assert cells[1].strip() == "z"


def test_artifact_paths_use_windows_safe_ticker_folder(tmp_path: Path) -> None:
    for ticker, folder in (("CON", "_CON"), ("con.a", "_CON.A"), ("BRK-B", "BRK-B")):
        bundle = _with_meta(make_bundle(), ticker=ticker)
        paths = rs.artifact_paths(bundle, tmp_path)
        assert paths.memo_path == tmp_path / folder / "2026-11-04_10-Q_memo.md"
        assert paths.bundle_path.parent == tmp_path / folder


@pytest.mark.parametrize(("umask", "mode"), [(0o022, 0o644), (0o077, 0o600), (0o002, 0o664)])
def test_written_files_respect_umask(
    tmp_path: Path, bundle: AnalysisBundle, umask: int, mode: int
) -> None:
    old = os.umask(umask)
    try:
        artifacts = rs.write_artifacts(bundle, tmp_path)
    finally:
        os.umask(old)
    assert os.umask(old) == old  # the writer restored the process umask
    for path in (artifacts.bundle_path, artifacts.memo_path):
        assert stat.S_IMODE(path.stat().st_mode) == mode, path
