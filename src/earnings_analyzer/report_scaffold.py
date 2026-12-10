"""Deterministic Markdown memo + JSON bundle writer (Workstream D).

Renders ``{YYYY-MM-DD}_{FORM}_bundle.json`` and ``{YYYY-MM-DD}_{FORM}_memo.md`` under
``{out_dir}/{TICKER}/`` where the date is the current filing's ``filing_date``. The memo holds
exact quantitative tables, quality flags, clickable EDGAR links and one placeholder block per
``models.QUALITATIVE_SECTIONS`` entry (format defined in ``models``).

Everything here is pure formatting of numbers already computed by ``metrics`` and
``diff_engine``: no value is recalculated, missing values render as ``n/a`` and the output is
byte-for-byte deterministic for a given bundle.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from earnings_analyzer.diff_engine import MODIFIED_MAX_SIMILARITY, MODIFIED_MIN_SIMILARITY
from earnings_analyzer.models import (
    FLAG_DILUTION_YOY_PCT,
    FLAG_FCF_CONVERSION_MIN_PCT,
    FLAG_SBC_PCT_FCF,
    FLAG_SBC_PCT_REVENUE,
    FLAG_SPREAD_BPS_THRESHOLD,
    QUALITATIVE_CLOSE_MARKER,
    QUALITATIVE_MARKER,
    QUALITATIVE_SECTIONS,
    AnalysisBundle,
    AnalysisWarning,
    BundleMetadata,
    DeltaUnit,
    FilingDiffResult,
    FilingRef,
    FinancialSummary,
    MetricUnit,
    MetricValue,
    ParagraphDiff,
    PeriodTable,
    QualityFlag,
    ReportArtifacts,
    fs_safe_component,
    prior_quarter_label,
    qualitative_open_marker,
)

logger = logging.getLogger(__name__)

Align = Literal["left", "right", "center"]

#: Rendered for every missing value (never ``None``/``nan``/``0``).
NA = "n/a"
#: Body of every not-yet-written qualitative block.
PENDING_TEXT = (
    "_Pending: run the `analyze-earnings` Claude Code skill to write this section from the bundle._"
)
#: Maximum characters of paragraph text quoted per ranked diff in the memo.
EXCERPT_MAX_CHARS = 300
#: Ranked diffs listed per comparison in the memo (the bundle holds all retained diffs).
TOP_DIFFS_IN_MEMO = 10

BUNDLE_SUFFIX = "_bundle.json"
MEMO_SUFFIX = "_memo.md"

#: (factor, suffix, decimals), largest first: ``$13.38B``, ``$612.0M``, ``$950K``.
_SCALES: tuple[tuple[float, str, int], ...] = (
    (1e12, "T", 2),
    (1e9, "B", 2),
    (1e6, "M", 1),
    (1e3, "K", 0),
)
_METRIC_GROUPS: tuple[tuple[str, str], ...] = (
    ("income", "Growth, Margins & Profitability"),
    ("cash_flow", "Cash Flow & Earnings Quality"),
    ("capital_allocation", "Dilution & Capital Return"),
    ("balance_sheet", "Balance Sheet & Solvency"),
)
_FLAG_STATUS_TEXT = {
    "triggered": "TRIGGERED",
    "clear": "clear",
    "insufficient_data": "insufficient data",
}
#: FCF conversion triggers when *below* its threshold; every other check when above.
_FLAG_BELOW_THRESHOLD = frozenset({"fcf_conversion_low"})
_COMPARISON_TITLES = {"sequential": "Sequential", "year_over_year": "Year-over-Year"}
_SAFE_PATH_PART_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HTML_START_RE = re.compile(r"<(?=[A-Za-z/!?])")
_PIPE_RUN_RE = re.compile(r"(\\*)\|")
#: The volatile tail of the memo's header line (timestamp + tool version), ignored when the
#: generated text of an existing memo is compared with a fresh rendering.
_VOLATILE_HEADER_RE = re.compile(r" · \*\*Generated:\*\*[^\n]*")
#: Fetcher warning: a fiscal-Q1 10-Q's sequential comparator is the Q3 10-Q (10-K in between).
SPANS_ANNUAL_REPORT_CODE = "sequential_spans_annual_report"
#: Fetcher warning: the 8-K text is the filing body because no EX-99 exhibit was found.
RELEASE_EXHIBIT_MISSING_CODE = "earnings_release_exhibit_missing"
_BLOCK_RE = re.compile(
    rf'<!--\s*{QUALITATIVE_MARKER}\s+id="(?P<id>[^"]+)"\s*-->'
    rf"(?P<body>(?:(?!<!--\s*/?{QUALITATIVE_MARKER}).)*?)"
    rf"<!--\s*/{QUALITATIVE_MARKER}\s*-->",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------


def _finite(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _has_nonzero_digit(text: str) -> bool:
    return any(ch in "123456789" for ch in text)


def _signed(body: str, value: float, *, plus: bool) -> str:
    """Prefix ``body`` (formatted from ``abs(value)``) with a sign; never ``-0``/``+0``."""
    if not _has_nonzero_digit(body):
        return body
    if value < 0:
        return f"-{body}"
    return f"+{body}" if plus else body


def _scaled(magnitude: float) -> str:
    """``magnitude >= 0`` with a T/B/M/K suffix (promoted when rounding reaches 1000)."""
    for index, (factor, suffix, decimals) in enumerate(_SCALES):
        if magnitude < factor:
            continue
        if round(magnitude / factor, decimals) >= 1000 and index > 0:
            factor, suffix, decimals = _SCALES[index - 1]
        return f"{magnitude / factor:,.{decimals}f}{suffix}"
    if round(magnitude, 2) >= 1000:
        factor, suffix, decimals = _SCALES[-1]
        return f"{magnitude / factor:,.{decimals}f}{suffix}"
    return f"{magnitude:,.0f}" if float(magnitude).is_integer() else f"{magnitude:,.2f}"


def format_value(value: float | None, unit: MetricUnit) -> str:
    """Human formatting (``$13.38B``, ``53.90%``, ``1.66B`` shares, ``2.72x``).

    USD amounts are scaled to T/B/M/K (``-$1.20B`` for negatives), per-share amounts keep two
    decimals (``$1.46``), percentages and multiples two decimals. Returns ``"n/a"`` for
    ``None`` (and, defensively, for NaN/inf).
    """
    number = _finite(value)
    if number is None:
        return NA
    magnitude = abs(number)
    if unit == "USD":
        return _signed(f"${_scaled(magnitude)}", number, plus=False)
    if unit == "USD/share":
        return _signed(f"${magnitude:,.2f}", number, plus=False)
    if unit == "shares":
        return _signed(_scaled(magnitude), number, plus=False)
    if unit == "%":
        return _signed(f"{magnitude:,.2f}%", number, plus=False)
    if unit == "x":
        return _signed(f"{magnitude:,.2f}x", number, plus=False)
    raise ValueError(f"unknown metric unit {unit!r}")


def format_delta(value: float | None, delta_unit: DeltaUnit) -> str:
    """Signed delta (``+16.0%``, ``-120 bps``, ``+0.15``); ``"n/a"`` for None."""
    number = _finite(value)
    if number is None:
        return NA
    magnitude = abs(number)
    if delta_unit == "pct":
        return _signed(f"{magnitude:,.1f}%", number, plus=True)
    if delta_unit == "bps":
        return _signed(f"{magnitude:,.0f} bps", number, plus=True)
    if delta_unit == "abs":
        return _signed(f"{magnitude:,.2f}", number, plus=True)
    raise ValueError(f"unknown delta unit {delta_unit!r}")


def _fmt_threshold_number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Markdown primitives
# ---------------------------------------------------------------------------


def _inline(text: str) -> str:
    """Single-line Markdown-safe text: whitespace collapsed, raw HTML (tags, comments such as
    a stray placeholder marker) neutralized; ``< 70%`` stays readable."""
    return _HTML_START_RE.sub("&lt;", " ".join(str(text).split()))


def _escape_pipes(text: str) -> str:
    """Escape every ``|`` as ``\\|`` and double any backslashes right before it.

    Renderer-independent: cmark-gfm (GitHub), markdown-it and Python-Markdown all keep the
    cell intact and show a literal ``\\|`` in filing text as ``\\|`` (not as an extra column).
    """
    return _PIPE_RUN_RE.sub(lambda m: m.group(1) * 2 + "\\|", text)


def _cell(value: object) -> str:
    return _escape_pipes(_inline(str(value)))


def render_markdown_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], align: Sequence[Align] | None = None
) -> str:
    """GitHub-flavored Markdown table; escapes ``|`` (and backslashes right before it) and
    collapses newlines inside cells.

    Every row must have exactly ``len(headers)`` cells (``ValueError`` otherwise). ``align``
    defaults to left for every column. No trailing newline.
    """
    if not headers:
        raise ValueError("a Markdown table needs at least one column")
    width = len(headers)
    alignment: Sequence[Align] = align if align is not None else ["left"] * width
    if len(alignment) != width:
        raise ValueError(f"align has {len(alignment)} entries for {width} columns")
    separators = {"left": ":---", "right": "---:", "center": ":---:"}
    try:
        separator = [separators[a] for a in alignment]
    except KeyError as exc:
        raise ValueError(f"invalid alignment {exc.args[0]!r}") from exc
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise ValueError(f"table row {number} has {len(row)} cells, expected {width}")
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return "\n".join(lines)


def excerpt(text: str | None, limit: int = EXCERPT_MAX_CHARS) -> str:
    """Whitespace-collapsed ``text`` clipped to at most ``limit`` characters (``…`` suffix)."""
    if limit < 2:
        raise ValueError("excerpt limit must be >= 2")
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    cut = flat[: limit - 1]
    space = cut.rfind(" ")
    if space >= int(limit * 0.6):
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "…"


def placeholder_block(section_id: str) -> str:
    """The pending qualitative block for ``section_id`` (markers from ``models``)."""
    return f"{qualitative_open_marker(section_id)}\n{PENDING_TEXT}\n{QUALITATIVE_CLOSE_MARKER}"


def find_unfilled_placeholders(memo_text: str) -> list[str]:
    """Section ids whose ``CLAUDE_QUALITATIVE_SECTION`` block is still present in ``memo_text``.

    A block counts as unfilled while its open and close markers are both present and the text
    between them is still the pending placeholder (or blank). Ids are returned once each, in
    order of appearance.
    """
    found: list[str] = []
    for match in _BLOCK_RE.finditer(memo_text):
        body = match.group("body").strip()
        if (not body or body.startswith("_Pending:")) and match.group("id") not in found:
            found.append(match.group("id"))
    return found


def _all_section_ids() -> list[str]:
    return [section_id for section_id, _ in QUALITATIVE_SECTIONS]


# ---------------------------------------------------------------------------
# Memo sections
# ---------------------------------------------------------------------------


def _fmt_date(value: date | None) -> str:
    return value.isoformat() if value is not None else NA


def _fmt_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _period_text(ref: FilingRef) -> str:
    label, end = ref.fiscal_period_label, ref.period_of_report
    if ref.form.upper().startswith("8-K"):
        return f"event {end.isoformat()}" if end else NA
    if label and end:
        return f"{label} (ended {end.isoformat()})"
    if label:
        return label
    return f"ended {end.isoformat()}" if end else NA


def _filing_link(ref: FilingRef) -> str:
    link = f"[{ref.accession_number}]({ref.sec_url})"
    if ref.primary_document_url:
        link += f" · [primary document]({ref.primary_document_url})"
    return link


def _filing_short(ref: FilingRef) -> str:
    label = f", {ref.fiscal_period_label}" if ref.fiscal_period_label else ""
    return f"{ref.form} filed {ref.filing_date.isoformat()}{label} ({_filing_link(ref)})"


def _render_header(bundle: AnalysisBundle) -> str:
    meta = bundle.metadata
    current = meta.current_filing
    title = (
        f"# {_inline(meta.company_name)} ({meta.ticker}) — {meta.form} Earnings & Filing Diff Memo"
    )
    end = _fmt_date(current.period_of_report)
    metrics_period = bundle.financials.current_period
    if current.fiscal_period_label:
        fiscal = f"{current.fiscal_period_label} (period ended {end})"
    elif metrics_period:
        # Never pair a fallback statement column with the filing's own period end.
        fiscal = (
            f"unverified (period ended {end}; metrics use statement column {metrics_period}, "
            "see Data Warnings)"
        )
    else:
        fiscal = f"{NA} (period ended {end})"
    meta_line = (
        f"**Fiscal period:** {fiscal} · "
        f"**Filed:** {current.filing_date.isoformat()} · "
        f"**Generated:** {_fmt_timestamp(meta.generated_at)} · "
        f"**Tool:** earnings-analyzer {meta.tool_version} (bundle schema {meta.schema_version})"
    )
    notice = (
        "> All numbers in this memo are computed deterministically by Python from SEC XBRL data "
        f"and stored in `{artifact_stem(bundle)}{BUNDLE_SUFFIX}`. Claude only writes the "
        "qualitative sections from that bundle and never recalculates or alters any figure."
    )
    return f"{title}\n\n{meta_line}\n\n{notice}"


def _render_sources(bundle: AnalysisBundle) -> str:
    meta = bundle.metadata
    annual = meta.period_basis == "annual"
    rows: list[list[str]] = []

    def add(role: str, ref: FilingRef | None) -> None:
        if ref is None:
            rows.append([role, NA, NA, NA, "not found on SEC EDGAR"])
        else:
            rows.append(
                [
                    role,
                    ref.form,
                    _period_text(ref),
                    ref.filing_date.isoformat(),
                    _filing_link(ref),
                ]
            )

    add("Current filing", meta.current_filing)
    add(
        "Prior fiscal year (sequential)" if annual else "Prior 10-Q (sequential)",
        meta.prior_sequential_filing,
    )
    if not annual:
        add("Same quarter last year (YoY)", meta.prior_year_filing)
    add("Earnings release (8-K)", meta.earnings_release_filing)
    if meta.transcript_path:
        rows.append(["Earnings call transcript", "local file", NA, NA, f"`{meta.transcript_path}`"])
    table = render_markdown_table(["Role", "Form", "Period", "Filed", "Link"], rows)
    notes = _source_notes(bundle)
    if not notes:
        return f"## Source Filings\n\n{table}"
    return f"## Source Filings\n\n{table}\n\n" + "\n".join(f"- {n}" for n in notes)


def _text_status(text: str | None, *, truncated: bool) -> str:
    if not text:
        return "no text in the bundle"
    size = f"{len(text):,} characters in the bundle"
    return f"truncated for size ({size})" if truncated else f"complete ({size})"


def _release_source(bundle: AnalysisBundle) -> str:
    exhibit = bundle.metadata.earnings_release_exhibit
    if exhibit:
        return f"exhibit {_inline(exhibit)}"
    if any(w.code == RELEASE_EXHIBIT_MISSING_CODE for w in bundle.warnings):
        return "the 8-K body (no EX-99 exhibit found)"
    return "source exhibit not recorded"


def sequential_spans_annual_report(bundle: AnalysisBundle) -> bool:
    """True when a 10-Q's sequential comparator is the 10-Q two quarters back (a fiscal-Q1
    10-Q vs the Q3 10-Q), so the annual report in between is not part of the diff.

    Signalled by the fetcher's ``sequential_spans_annual_report`` warning; label arithmetic
    (``Q1 Y`` vs ``Q3 Y-1``) is the fallback for bundles built without that warning.
    """
    meta = bundle.metadata
    if meta.period_basis != "quarterly" or meta.prior_sequential_filing is None:
        return False
    if any(w.code == SPANS_ANNUAL_REPORT_CODE for w in bundle.warnings):
        return True
    current = meta.current_filing.fiscal_period_label
    prior = meta.prior_sequential_filing.fiscal_period_label
    if not current or not prior or not current.startswith("Q1 "):
        return False
    previous = prior_quarter_label(current)
    return previous is not None and prior_quarter_label(previous) == prior


def _spans_annual_note(meta: BundleMetadata) -> str:
    prior = meta.prior_sequential_filing
    parts = []
    if prior is not None and prior.fiscal_period_label:
        parts.append(prior.fiscal_period_label)
    if prior is not None and prior.period_of_report is not None:
        parts.append(f"ended {prior.period_of_report.isoformat()}")
    period = f" ({', '.join(parts)})" if parts else ""
    return (
        f"The sequential comparator is the prior 10-Q{period}, two quarters back: the "
        "annual report (10-K) filed in between is not diffed, so `removed` paragraphs may have "
        "moved into the 10-K or been updated there; they are not necessarily dropped "
        "disclosures."
    )


def _source_notes(bundle: AnalysisBundle) -> list[str]:
    meta = bundle.metadata
    notes: list[str] = []
    if meta.earnings_release_filing is not None:
        status = _text_status(
            bundle.filing_diff.earnings_release_8k_text,
            truncated=meta.earnings_release_truncated,
        )
        notes.append(f"Earnings release text: {_release_source(bundle)}; {status}.")
    if meta.transcript_path:
        status = _text_status(
            bundle.filing_diff.transcript_text, truncated=meta.transcript_truncated
        )
        notes.append(f"Call transcript text: {status}.")
    if sequential_spans_annual_report(bundle):
        notes.append(_spans_annual_note(meta))
    return notes


def _render_placeholder_section(index: int) -> str:
    section_id, title = QUALITATIVE_SECTIONS[index]
    return f"## {index + 1}. {title}\n\n{placeholder_block(section_id)}"


def _period_header(label: str | None, fallback: str) -> str:
    return label if label else fallback


def _metric_rows(metrics: Sequence[MetricValue], *, annual: bool) -> list[list[str]]:
    rows: list[list[str]] = []
    for m in metrics:
        row = [m.name, format_value(m.current, m.unit)]
        if not annual:
            row += [format_value(m.prior_qoq, m.unit), format_delta(m.qoq_delta, m.delta_unit)]
        row += [
            format_value(m.prior_yoy, m.unit),
            format_delta(m.yoy_delta, m.delta_unit),
            m.note or "",
        ]
        rows.append(row)
    return rows


def metrics_period_caveat(bundle: AnalysisBundle) -> str | None:
    """Plain-English caution when the metrics' statement column is not verified to be the
    current filing's own fiscal period; ``None`` when it is (or when there is no column)."""
    label = bundle.metadata.current_filing.fiscal_period_label
    column = bundle.financials.current_period
    if column is None:
        return None
    if label is None:
        return (
            "the filing's fiscal period could not be verified against the statement columns, "
            f"so these figures are for statement column {column}, the newest available, which "
            "may be an earlier period than the filing (see Data Warnings)."
        )
    if label != column:
        return (
            f"these figures are for statement column {column}, not the filing's fiscal period "
            f"{label} (see Data Warnings)."
        )
    return None


def _render_key_metrics(fin: FinancialSummary, *, caveat: str | None = None) -> str:
    annual = fin.period_basis == "annual"
    current = _period_header(fin.current_period, "Current")
    yoy = _period_header(fin.prior_yoy_period, "Prior year")
    if annual:
        headers = ["Metric", current, yoy, "YoY Δ", "Note"]
        align: list[Align] = ["left", "right", "right", "right", "left"]
        basis = f"Basis: annual — {current} vs {yoy} (10-K: fiscal year over fiscal year)."
    else:
        qoq = _period_header(fin.prior_qoq_period, "Prior quarter")
        headers = ["Metric", current, qoq, "QoQ Δ", yoy, "YoY Δ", "Note"]
        align = ["left", "right", "right", "right", "right", "right", "left"]
        basis = f"Basis: quarterly — {current}; QoQ vs {qoq}; YoY vs {yoy}."
    parts = [
        "## Key Metrics",
        f"{basis} Δ columns: growth in % (relative change), margins and other % ratios in bps, "
        "multiples (x) as absolute differences. USD amounts are scaled for display; exact "
        "values are in the bundle.",
    ]
    if caveat:
        parts.append(f"**Caution:** {caveat}")
    for group, title in _METRIC_GROUPS:
        metrics: list[MetricValue] = getattr(fin, group)
        body = (
            render_markdown_table(headers, _metric_rows(metrics, annual=annual), align)
            if metrics
            else "_No metrics available for this group._"
        )
        parts.append(f"### {title}\n\n{body}")
    return "\n\n".join(parts)


def _flag_observed(flag: QualityFlag) -> str:
    if flag.unit == "bps":
        return format_delta(flag.observed, "bps")
    if flag.unit == "%":
        return format_value(flag.observed, "%")
    value = _finite(flag.observed)
    return NA if value is None else _fmt_threshold_number(value)


def _flag_threshold(flag: QualityFlag) -> str:
    value = _finite(flag.threshold)
    if value is None:
        return NA
    comparator = "<" if flag.code in _FLAG_BELOW_THRESHOLD else ">"
    if flag.unit == "bps":
        return f"{comparator} {_fmt_threshold_number(value)} bps"
    if flag.unit == "%":
        return f"{comparator} {format_value(value, '%')}"
    return f"{comparator} {_fmt_threshold_number(value)}"


def _render_flags(fin: FinancialSummary) -> str:
    flags = fin.quality_flags
    if not flags:
        return "## Automated Quality Flags\n\n_No quality checks were evaluated._"
    triggered = [f.code for f in flags if f.status == "triggered"]
    insufficient = sum(1 for f in flags if f.status == "insufficient_data")
    codes = f" ({', '.join(f'`{c}`' for c in triggered)})" if triggered else ""
    summary = (
        f"**{len(triggered)} of {len(flags)} checks triggered**{codes}; "
        f"{insufficient} with insufficient data."
    )
    rows = [
        [
            f"{f.title} (`{f.code}`)",
            _FLAG_STATUS_TEXT.get(f.status, f.status),
            _flag_observed(f),
            _flag_threshold(f),
            f.detail,
        ]
        for f in flags
    ]
    table = render_markdown_table(
        ["Check", "Status", "Observed", "Threshold", "Detail"],
        rows,
        ["left", "left", "right", "right", "left"],
    )
    return f"## Automated Quality Flags\n\n{summary}\n\n{table}"


def _render_period_table(title: str, table: PeriodTable, empty: str) -> str:
    if not table.periods or not table.rows:
        return f"## {title}\n\n{empty}"
    headers = ["Metric", *table.periods]
    rows = [[row.name, *(format_value(v, row.unit) for v in row.values)] for row in table.rows]
    align: list[Align] = ["left", *(["right"] * len(table.periods))]
    note = "Newest period first."
    return f"## {title}\n\n{note}\n\n{render_markdown_table(headers, rows, align)}"


def _count(counts: dict[str, int], key: str) -> str:
    value = counts.get(key)
    return NA if value is None else str(value)


def _diff_heading(result: FilingDiffResult) -> str:
    label = _COMPARISON_TITLES.get(result.comparison, result.comparison)
    current = result.current_filing
    prior = result.prior_filing
    if prior is None:
        return f"### {label}"
    cur_text = current.fiscal_period_label or f"{current.form} {current.filing_date.isoformat()}"
    prior_text = prior.fiscal_period_label or f"{prior.form} {prior.filing_date.isoformat()}"
    return f"### {label}: {cur_text} vs {prior_text}"


def _diff_sections(result: FilingDiffResult) -> list[str]:
    """Compared sections first, then any other section with counts or retained diffs."""
    sections = list(result.sections_compared)
    for name in [*result.section_counts, *(d.section_name for d in result.diffs)]:
        if name not in sections:
            sections.append(name)
    return sections


def _render_section_counts(result: FilingDiffResult) -> str:
    """Exact per-section counts before the cap (``section_counts``) + retained diffs."""
    kinds = ("added", "removed", "modified")
    rows: list[list[str]] = []
    for section in _diff_sections(result):
        counts = result.section_counts.get(section, {})
        retained = sum(1 for d in result.diffs if d.section_name == section)
        rows.append([section, *(_count(counts, kind) for kind in kinds), str(retained)])
    rows.append(
        ["Total", *(_count(result.diff_counts, kind) for kind in kinds), str(len(result.diffs))]
    )
    table = render_markdown_table(
        ["Section", "Added", "Removed", "Modified", "Retained"],
        rows,
        ["left", "right", "right", "right", "right"],
    )
    return (
        f"{table}\n\nAdded / Removed / Modified count every change before the cap; Retained = "
        "diffs kept in the bundle (the ranked list below)."
    )


def _render_diff_counts(result: FilingDiffResult) -> str:
    if result.section_counts:
        return _render_section_counts(result)
    sections = _diff_sections(result)
    capped = len(result.diffs) < result.total_diffs_before_cap
    rows: list[list[str]] = []
    for section in sections:
        in_section = [d for d in result.diffs if d.section_name == section]
        rows.append(
            [
                f"{section} (retained)" if capped else section,
                *(
                    str(sum(1 for d in in_section if d.change_type == kind))
                    for kind in ("added", "removed", "modified")
                ),
            ]
        )
    rows.append(
        [
            "All sections, before cap" if capped else "Total",
            _count(result.diff_counts, "added"),
            _count(result.diff_counts, "removed"),
            _count(result.diff_counts, "modified"),
        ]
    )
    return render_markdown_table(
        ["Section", "Added", "Removed", "Modified"], rows, ["left", "right", "right", "right"]
    )


def _render_radar(result: FilingDiffResult) -> str:
    hits = [(topic, n) for topic, n in result.topic_counts.items() if n > 0]
    if not hits:
        return "_No radar topics flagged._"
    hits.sort(key=lambda item: -item[1])  # stable: ties keep radar order
    rows = [[topic, str(n)] for topic, n in hits]
    return render_markdown_table(["Radar topic", "Diffs flagging"], rows, ["left", "right"])


def _diff_row(rank: int, d: ParagraphDiff) -> list[str]:
    similarity = f"{d.similarity_score:.2f}" if d.change_type == "modified" else "—"
    change = f"{d.change_type} †" if d.truncated else d.change_type
    text = d.new_text if d.new_text is not None else d.old_text
    return [
        str(rank),
        d.section_name,
        change,
        similarity,
        ", ".join(d.flagged_topics) or "—",
        excerpt(text),
    ]


def _render_top_diffs(result: FilingDiffResult) -> str:
    if not result.diffs:
        return "_No material paragraph changes detected._"
    shown = result.diffs[:TOP_DIFFS_IN_MEMO]
    rows = [_diff_row(rank, d) for rank, d in enumerate(shown, start=1)]
    table = render_markdown_table(
        ["#", "Section", "Change", "Similarity", "Topics", "Excerpt"],
        rows,
        ["right", "left", "left", "right", "left", "left"],
    )
    notes = [
        f"Top {len(shown)} of {len(result.diffs)} retained diffs, ranked by materiality "
        "(full paragraph text for every retained diff is in the bundle)."
    ]
    if any(d.truncated for d in shown):
        notes.append("† Paragraph text was clipped for size in the bundle.")
    return "\n\n".join([table, *notes])


def _bundled_text(text: str | None, *, truncated: bool, missing: str) -> str:
    if not text:
        return missing
    clipped = "; truncated for size" if truncated else ""
    return f"included in the bundle ({len(text):,} characters{clipped})"


def _render_one_diff(result: FilingDiffResult, *, bundle: AnalysisBundle | None = None) -> str:
    """One comparison; ``bundle`` is given for the primary (sequential) diff only, which also
    carries the 8-K / transcript text status and the two-quarters-back note."""
    parts = [_diff_heading(result)]
    current = f"**Current:** {_filing_short(result.current_filing)}"
    if result.prior_filing is None:
        parts.append(
            f"{current} · **Prior:** none found, so no narrative diff was produced for this "
            "comparison."
        )
    else:
        parts.append(f"{current} · **Prior:** {_filing_short(result.prior_filing)}")
    compared = ", ".join(result.sections_compared) or "none"
    missing = ", ".join(result.sections_missing) or "none"
    parts.append(
        f"Sections compared: {compared}. Sections missing: {missing}. "
        f"Diffs: {result.total_diffs_before_cap} before cap, {len(result.diffs)} retained."
    )
    if bundle is not None:
        meta = bundle.metadata
        release = _bundled_text(
            result.earnings_release_8k_text,
            truncated=meta.earnings_release_truncated,
            missing="not available",
        )
        transcript = _bundled_text(
            result.transcript_text, truncated=meta.transcript_truncated, missing="not provided"
        )
        parts.append(f"8-K earnings release text: {release}. Call transcript: {transcript}.")
        if sequential_spans_annual_report(bundle):
            parts.append(f"**Note:** {_spans_annual_note(meta)}")
    if result.prior_filing is not None:
        parts.append(_render_diff_counts(result))
        parts.append(f"**Radar topics**\n\n{_render_radar(result)}")
        parts.append(f"**Top ranked diffs**\n\n{_render_top_diffs(result)}")
    return "\n\n".join(parts)


def _render_diff_summary(bundle: AnalysisBundle) -> str:
    parts = ["## Filing Diff Summary", _render_one_diff(bundle.filing_diff, bundle=bundle)]
    if bundle.filing_diff_yoy is not None:
        parts.append(_render_one_diff(bundle.filing_diff_yoy))
    return "\n\n".join(parts)


def _warning_bullet(warning: AnalysisWarning, extra: int = 0) -> str:
    more = f" (and {extra} more like this in the bundle's warnings)" if extra else ""
    return f"- **{warning.source}/{warning.code}**: {_inline(warning.message)}{more}"


def _note_bullets(notes: Iterable[AnalysisWarning]) -> list[str]:
    """One bullet per (source, code): the first message, plus how many more share it."""
    groups: dict[tuple[str, str], list[AnalysisWarning]] = {}
    for note in notes:
        groups.setdefault((note.source, note.code), []).append(note)
    return [_warning_bullet(items[0], len(items) - 1) for items in groups.values()]


def _render_warnings(warnings: Sequence[AnalysisWarning]) -> str:
    """Data-quality warnings (``severity == "warning"``) as bullets, then a short "Notes" list
    of benign ``info`` items (grouped by code)."""
    gaps = [w for w in warnings if w.severity != "info"]
    notes = [w for w in warnings if w.severity == "info"]
    body = "\n".join(_warning_bullet(w) for w in gaps) if gaps else "None."
    if notes:
        body += "\n\n**Notes** (informational, no data gap):\n\n" + "\n".join(_note_bullets(notes))
    return f"## Data Warnings\n\n{body}"


def _render_methodology(bundle: AnalysisBundle) -> str:
    spread = _fmt_threshold_number(FLAG_SPREAD_BPS_THRESHOLD)
    bullets = [
        "Source: standardized SEC XBRL financial data (edgartools company facts) for the "
        "statements and the filings' own text for the narrative diff. Monetary values are raw "
        "USD as reported; display scaling ($T/$B/$M/$K) happens only in this memo.",
        "Growth deltas (%): (current - prior) / |prior| x 100; n/a when either side is "
        "missing or the prior value is 0.",
        "Margin and ratio deltas (bps): (current % - prior %) x 100, e.g. +1.2 percentage "
        "points = +120 bps. Multiples (x): absolute difference.",
        "Quarterly basis (10-Q): QoQ vs the previous fiscal quarter and YoY vs the same "
        "fiscal quarter one year earlier, matched by period label. Annual basis (10-K): FY vs "
        "prior FY.",
        "Free cash flow (FCF) = Operating Cash Flow - CapEx. FCF margin = FCF / revenue; FCF "
        "conversion = FCF / net income; SBC % of revenue and % of FCF; net cash = cash & "
        "short-term investments - total debt; current ratio = current assets / current "
        "liabilities.",
        f"Flag `ar_outpacing_revenue` / `inventory_outpacing_revenue`: YoY growth of accounts "
        f"receivable / inventory minus YoY revenue growth > {spread} bps.",
        f"Flag `fcf_conversion_low`: FCF / net income < "
        f"{_fmt_threshold_number(FLAG_FCF_CONVERSION_MIN_PCT)}% (evaluated only when net "
        "income > 0).",
        f"Flag `share_dilution`: diluted weighted-average shares YoY growth > "
        f"{_fmt_threshold_number(FLAG_DILUTION_YOY_PCT)}%.",
        f"Flag `sbc_excessive`: stock-based compensation > "
        f"{_fmt_threshold_number(FLAG_SBC_PCT_REVENUE)}% of revenue or > "
        f"{_fmt_threshold_number(FLAG_SBC_PCT_FCF)}% of FCF.",
        "Narrative diff: Risk Factors and MD&A paragraphs are normalized and aligned between "
        f"filings; a pair with similarity between {MODIFIED_MIN_SIMILARITY:.2f} and "
        f"{MODIFIED_MAX_SIMILARITY:.2f} is `modified`, lower is removed + added. A pair above "
        f"{MODIFIED_MAX_SIMILARITY:.2f} is ignored as a trivial edit (typo, formatting, date "
        "roll-forward) unless it contains a material small edit (e.g. a negation, modality or "
        "direction flip, an added or deleted clause, or a changed guidance figure); it is then "
        "reported as `modified` with only the changed sentences, so its similarity can be "
        "outside that band. Diffs are tagged with the keyword radar, ranked by materiality "
        f"and capped at {bundle.metadata.max_diffs} per comparison.",
        "Missing inputs are shown as n/a and are never replaced by zero; every gap is listed "
        "under Data Warnings.",
    ]
    return "## Appendix: Methodology\n\n" + "\n".join(f"- {b}" for b in bullets)


def render_memo(bundle: AnalysisBundle) -> str:
    """The full Markdown research memo for ``bundle`` (deterministic, ends with a newline)."""
    fin = bundle.financials
    blocks = [
        _render_header(bundle),
        _render_sources(bundle),
        _render_placeholder_section(0),
        _render_key_metrics(fin, caveat=metrics_period_caveat(bundle)),
        _render_flags(fin),
        _render_period_table(
            "Quarterly Trend", fin.raw_period_table, "_No quarterly history available._"
        ),
    ]
    if fin.annual_period_table is not None:
        blocks.append(
            _render_period_table(
                "Annual Trend", fin.annual_period_table, "_No annual history available._"
            )
        )
    blocks += [
        _render_placeholder_section(1),
        _render_diff_summary(bundle),
        _render_placeholder_section(2),
        _render_placeholder_section(3),
        _render_placeholder_section(4),
        _render_placeholder_section(5),
        _render_warnings(bundle.warnings),
        _render_methodology(bundle),
    ]
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> float:
    raise ValueError(f"bundle JSON contains a non-finite number token {token!r}")


def bundle_to_json(bundle: AnalysisBundle) -> str:
    """Pretty JSON for the bundle (no NaN/Infinity tokens; ``ValueError`` if any slip in)."""
    text = bundle.to_json(indent=2)
    json.loads(text, parse_constant=_reject_constant)
    return text


def _safe_path_part(text: str, what: str) -> str:
    cleaned = _SAFE_PATH_PART_RE.sub("-", text.strip()).strip("-")
    if not cleaned or set(cleaned) <= {"."}:
        raise ValueError(f"cannot build a file name from {what} {text!r}")
    return cleaned


def artifact_stem(bundle: AnalysisBundle) -> str:
    """``{filing_date:%Y-%m-%d}_{form}``, e.g. ``2026-11-04_10-Q`` (``/`` in form -> ``-``)."""
    current = bundle.metadata.current_filing
    form = _safe_path_part(current.form.replace("/", "-"), "form")
    return f"{current.filing_date:%Y-%m-%d}_{form}"


def artifact_paths(bundle: AnalysisBundle, out_dir: Path = Path("reports")) -> ReportArtifacts:
    """Where ``write_artifacts`` puts the bundle JSON and the memo (nothing is written).

    The ticker folder is ``models.fs_safe_component`` of the ticker, so Windows device names
    stay usable (``CON`` -> ``_CON``).
    """
    ticker = fs_safe_component(_safe_path_part(bundle.metadata.ticker.upper(), "ticker"))
    directory = Path(out_dir) / ticker
    stem = artifact_stem(bundle)
    return ReportArtifacts(
        bundle_path=directory / f"{stem}{BUNDLE_SUFFIX}",
        memo_path=directory / f"{stem}{MEMO_SUFFIX}",
    )


def memo_has_analysis(memo_path: Path) -> bool:
    """True when ``memo_path`` exists and Claude has filled (part of) its qualitative blocks,
    i.e. fewer than all placeholder blocks are still pending. Blank files count as unfilled."""
    path = Path(memo_path)
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return False
    return not set(_all_section_ids()) <= set(find_unfilled_placeholders(text))


# ---------------------------------------------------------------------------
# Generated text vs. an existing memo (stale-memo protection)
# ---------------------------------------------------------------------------


class StaleMemoError(RuntimeError):
    """A memo with Claude's analysis exists, but its generated (Python-rendered) text no longer
    matches the bundle being written, so keeping it would silently desynchronize memo and
    bundle. Nothing was written; ``changed_lines`` lists the generated lines that differ."""

    def __init__(self, memo_path: Path, changed_lines: Sequence[str]) -> None:
        self.memo_path = Path(memo_path)
        self.changed_lines = list(changed_lines)
        super().__init__(
            f"{self.memo_path} already contains Claude's analysis, but its generated tables and "
            "figures do not match the bundle from this build, so neither file was written."
        )


def normalize_generated_text(text: str) -> str:
    """``text`` without the volatile header fields (generation timestamp and tool version)."""
    return _VOLATILE_HEADER_RE.sub("", text)


def generated_segments(memo_text: str) -> list[str]:
    """The Python-generated parts of a memo, in order.

    Every ``CLAUDE_QUALITATIVE_SECTION`` block (pending, or filled inside its markers) is cut
    out; the remaining segments are stripped and normalized with
    ``normalize_generated_text``. Two renderings with equal segments show the same figures,
    tables, warnings and diff ranks.
    """
    text = normalize_generated_text(memo_text)
    segments: list[str] = []
    start = 0
    for match in _BLOCK_RE.finditer(text):
        segments.append(text[start : match.start()])
        start = match.end()
    segments.append(text[start:])
    return [s.strip() for s in segments if s.strip()]


def _changed_lines(memo_text: str, fresh_memo: str) -> list[str]:
    memo = normalize_generated_text(memo_text)
    memo_lines = set(memo.splitlines())
    changed: list[str] = []
    for segment in generated_segments(fresh_memo):
        if segment in memo:
            continue
        lines = [x for x in segment.splitlines() if x.strip() and x not in memo_lines]
        for line in lines or segment.splitlines()[:1]:
            if line not in changed:
                changed.append(line)
    return changed


def changed_generated_lines(memo_text: str, bundle: AnalysisBundle) -> list[str]:
    """Generated lines of ``render_memo(bundle)`` that ``memo_text`` does not contain verbatim
    (volatile header fields ignored). Empty when the memo's tables, figures and diff ranks
    match ``bundle``, whether or not its qualitative blocks are filled."""
    return _changed_lines(memo_text, render_memo(bundle))


def _read_bundle(path: Path) -> AnalysisBundle | None:
    try:
        return AnalysisBundle.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, unreadable or from an incompatible schema
        return None


def _file_mode() -> int:
    """Mode for new report files: ``0o666`` minus the process umask (e.g. ``0o644``)."""
    mask = os.umask(0o022)
    os.umask(mask)
    return 0o666 & ~mask


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 ``text`` via a temp file in the same directory + ``os.replace``.

    The file gets normal permissions (``0o666`` minus the umask) instead of ``mkstemp``'s
    private ``0o600``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, _file_mode())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def write_artifacts(
    bundle: AnalysisBundle, out_dir: Path = Path("reports"), *, force: bool = False
) -> ReportArtifacts:
    """Write bundle JSON + memo Markdown under ``out_dir/{TICKER}/`` and return their paths.

    Without an existing analysis (or with ``force``) both files are (re)written. When the memo
    already holds Claude's analysis (``memo_has_analysis``) it is never rewritten
    (``memo_preserved=True``), and the memo and the bundle are kept consistent:

    * the bundle on disk renders the same generated text as ``bundle`` (a same-input rebuild:
      only the timestamp differs): both files are kept as they are;
    * otherwise, the memo's generated text matches ``bundle``: the new bundle is written;
    * otherwise: ``StaleMemoError`` and nothing is written (re-run with ``force`` to discard
      the analysis, or move the memo aside).

    Writes are atomic (temp + replace) with normal file permissions.
    """
    paths = artifact_paths(bundle, out_dir)
    fresh_memo = render_memo(bundle)
    bundle_text = bundle_to_json(bundle) + "\n"
    if force or not memo_has_analysis(paths.memo_path):
        _atomic_write_text(paths.bundle_path, bundle_text)
        _atomic_write_text(paths.memo_path, fresh_memo)
        return paths
    kept = paths.model_copy(update={"memo_preserved": True})
    previous = _read_bundle(paths.bundle_path)
    if previous is not None and generated_segments(render_memo(previous)) == generated_segments(
        fresh_memo
    ):
        logger.info(
            "Keeping %s and the bundle it was written from (%s): the rebuilt bundle renders the "
            "same tables and figures",
            paths.memo_path,
            paths.bundle_path,
        )
        return kept
    existing = paths.memo_path.read_text(encoding="utf-8", errors="replace")
    changed = _changed_lines(existing, fresh_memo)
    if changed:
        raise StaleMemoError(paths.memo_path, changed)
    _atomic_write_text(paths.bundle_path, bundle_text)
    logger.info("Keeping %s: its generated text matches the rebuilt bundle", paths.memo_path)
    return kept
