"""Shared Pydantic v2 contracts: the SINGLE SOURCE OF TRUTH for every module.

Data flow::

    fetcher.fetch_analysis_inputs()  -> FetchResult          (SEC I/O + local cache)
    metrics.summarize_statements()   -> FinancialSummary     (deterministic math)
    diff_engine.build_filing_diff()  -> FilingDiffResult     (narrative diff + radar)
    pipeline.assemble_bundle()       -> AnalysisBundle       (everything Claude may read)
    report_scaffold.write_artifacts()-> {date}_{form}_bundle.json + {date}_{form}_memo.md

Numeric conventions (every producer and consumer MUST follow these):

* Monetary amounts are raw USD floats exactly as reported in XBRL (no scaling to $M/$B).
  Display scaling happens only in ``report_scaffold``.
* ``unit == "%"`` values are percentage points: ``53.9`` means 53.9 %.
* ``delta_unit == "pct"``: relative change in percent, ``(cur - prior) / abs(prior) * 100``;
  ``None`` when either side is missing or ``prior == 0``.
* ``delta_unit == "bps"``: difference of two ``%`` values times 100 (``+1.2pp == 120.0``).
* ``delta_unit == "abs"``: plain difference ``cur - prior`` (used for ``x`` ratios).
* Missing data is ``None``. NaN/inf are never stored: ``OptFloat`` coerces them to ``None``
  on validation, so JSON output never contains ``NaN``. Missing values are NEVER replaced
  by ``0``; producers record an ``AnalysisWarning`` instead.

Do not edit this module from a single workstream: it is the frozen interface between
fetcher, metrics, diff_engine, report_scaffold/cli and the Claude Code skill.
"""

from __future__ import annotations

import math
import numbers
import re
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import pandas as pd
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Literal vocabularies
# ---------------------------------------------------------------------------

FormType = Literal["10-Q", "10-K", "10-Q/A", "10-K/A"]
FormChoice = Literal["auto", "10-Q", "10-K"]
ChangeType = Literal["added", "removed", "modified"]
ComparisonBasis = Literal["sequential", "year_over_year"]
PeriodBasis = Literal["quarterly", "annual"]
StatementKind = Literal["income", "balance_sheet", "cash_flow"]
Frequency = Literal["quarterly", "annual"]
MetricUnit = Literal["USD", "USD/share", "shares", "%", "x"]
DeltaUnit = Literal["pct", "bps", "abs"]
MetricGroup = Literal["income", "cash_flow", "capital_allocation", "balance_sheet"]
FlagCode = Literal[
    "ar_outpacing_revenue",
    "inventory_outpacing_revenue",
    "fcf_conversion_low",
    "share_dilution",
    "sbc_excessive",
]
FlagStatus = Literal["triggered", "clear", "insufficient_data"]
Severity = Literal["info", "warning", "critical"]
WarningSource = Literal["fetcher", "metrics", "diff_engine", "pipeline", "report", "cli"]
TranscriptSource = Literal["explicit", "auto_discovered"]
WarningSeverity = Literal["info", "warning"]

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

#: Canonical narrative section names used as keys in ``FilingSections.sections`` and as
#: ``ParagraphDiff.section_name``. 10-K: Item 1A / Item 7. 10-Q: Part II Item 1A / Part I Item 2.
SECTION_RISK_FACTORS = "Risk Factors"
SECTION_MDNA = "MD&A"
CANONICAL_SECTIONS: tuple[str, ...] = (SECTION_RISK_FACTORS, SECTION_MDNA)

#: High-signal investor keyword radar (topic names). ``diff_engine`` owns the regex patterns
#: that detect each topic; these strings are the topic identifiers that appear in
#: ``ParagraphDiff.flagged_topics`` and ``FilingDiffResult.topic_counts``.
DEFAULT_RADAR_TOPICS: tuple[str, ...] = (
    "guidance",
    "outlook",
    "tariff",
    "macro",
    "margin",
    "pricing",
    "competition",
    "customer concentration",
    "backlog",
    "RPO",
    "restructuring",
    "impairment",
    "goodwill",
    "liquidity",
    "covenant",
    "litigation",
    "investigation",
    "material weakness",
    "going concern",
    "AI",
    "capex",
)

#: Thresholds for the automated red-flag checks (single source for metrics, memo and skill).
FLAG_SPREAD_BPS_THRESHOLD = 500.0  # AR / inventory YoY growth minus revenue YoY growth
FLAG_FCF_CONVERSION_MIN_PCT = 70.0  # FCF / net income, only evaluated when net income > 0
FLAG_DILUTION_YOY_PCT = 2.0  # diluted weighted-average share count YoY growth
FLAG_SBC_PCT_REVENUE = 15.0
FLAG_SBC_PCT_FCF = 50.0

#: Memo placeholders. Each qualitative block in ``{date}_{form}_memo.md`` is written as::
#:
#:     <!-- CLAUDE_QUALITATIVE_SECTION id="executive_verdict" -->
#:     _Pending: run the analyze-earnings skill ..._
#:     <!-- /CLAUDE_QUALITATIVE_SECTION -->
#:
#: The analyze-earnings skill replaces each whole block (both markers included) with its
#: analysis; a finished memo therefore contains no ``CLAUDE_QUALITATIVE_SECTION`` string.
QUALITATIVE_MARKER = "CLAUDE_QUALITATIVE_SECTION"
QUALITATIVE_CLOSE_MARKER = f"<!-- /{QUALITATIVE_MARKER} -->"
QUALITATIVE_SECTIONS: tuple[tuple[str, str], ...] = (
    ("executive_verdict", "Executive Verdict"),
    ("financial_quality", "Financial Quality & Margin Drivers"),
    ("diff_audit", "What Changed in the Filing (Diff Audit)"),
    ("kpi_guidance", "KPI & Guidance Watch"),
    ("bear_bull", "Steel-Manned Bear Case vs. Bull Case"),
    ("questions", "3 Concrete Questions to Track Next Quarter"),
)


def qualitative_open_marker(section_id: str) -> str:
    """Opening HTML-comment marker for the qualitative block ``section_id``."""
    return f'<!-- {QUALITATIVE_MARKER} id="{section_id}" -->'


class MetricSpec(NamedTuple):
    key: str
    name: str
    group: MetricGroup
    unit: MetricUnit
    delta_unit: DeltaUnit


#: Every metric ``metrics`` must emit, in display order. ``FinancialSummary`` always carries
#: one ``MetricValue`` per entry (values ``None`` + a ``note`` when inputs are missing), so the
#: memo tables and the skill can rely on stable keys.
METRIC_CATALOG: tuple[MetricSpec, ...] = (
    # Growth, margins & leverage
    MetricSpec("revenue", "Revenue", "income", "USD", "pct"),
    MetricSpec("gross_profit", "Gross Profit", "income", "USD", "pct"),
    MetricSpec("operating_income", "Operating Income", "income", "USD", "pct"),
    MetricSpec("net_income", "Net Income", "income", "USD", "pct"),
    MetricSpec("eps_diluted", "Diluted EPS", "income", "USD/share", "pct"),
    MetricSpec("gross_margin", "Gross Margin", "income", "%", "bps"),
    MetricSpec("operating_margin", "Operating Margin", "income", "%", "bps"),
    MetricSpec("net_margin", "Net Margin", "income", "%", "bps"),
    # Cash & earnings quality
    MetricSpec("operating_cash_flow", "Operating Cash Flow", "cash_flow", "USD", "pct"),
    MetricSpec("capex", "Capital Expenditures", "cash_flow", "USD", "pct"),
    MetricSpec("free_cash_flow", "Free Cash Flow (OCF - CapEx)", "cash_flow", "USD", "pct"),
    MetricSpec("fcf_margin", "FCF Margin", "cash_flow", "%", "bps"),
    MetricSpec("fcf_conversion", "FCF / Net Income Conversion", "cash_flow", "%", "bps"),
    # Dilution & capital return
    MetricSpec("sbc", "Stock-Based Compensation", "capital_allocation", "USD", "pct"),
    MetricSpec("sbc_pct_revenue", "SBC % of Revenue", "capital_allocation", "%", "bps"),
    MetricSpec("sbc_pct_fcf", "SBC % of FCF", "capital_allocation", "%", "bps"),
    MetricSpec(
        "diluted_shares", "Diluted Weighted Avg. Shares", "capital_allocation", "shares", "pct"
    ),
    MetricSpec("dividends", "Dividends Paid", "capital_allocation", "USD", "pct"),
    MetricSpec("buybacks", "Share Repurchases", "capital_allocation", "USD", "pct"),
    # Balance sheet & solvency
    MetricSpec(
        "cash_and_st_investments", "Cash & Short-Term Investments", "balance_sheet", "USD", "pct"
    ),
    MetricSpec("total_debt", "Total Debt", "balance_sheet", "USD", "pct"),
    MetricSpec("net_cash", "Net Cash / (Net Debt)", "balance_sheet", "USD", "pct"),
    MetricSpec("current_ratio", "Current Ratio", "balance_sheet", "x", "abs"),
    MetricSpec("accounts_receivable", "Accounts Receivable", "balance_sheet", "USD", "pct"),
    MetricSpec("inventory", "Inventory", "balance_sheet", "USD", "pct"),
)
METRIC_SPECS: dict[str, MetricSpec] = {spec.key: spec for spec in METRIC_CATALOG}

# ---------------------------------------------------------------------------
# Period-label helpers ("Q3 2026", "FY 2025" — the edgartools company-facts convention)
# ---------------------------------------------------------------------------

PERIOD_LABEL_RE = re.compile(r"^(Q[1-4]|FY) (\d{4})$")


def is_period_label(label: object) -> bool:
    """True for edgartools period column labels such as ``"Q3 2026"`` or ``"FY 2025"``."""
    return isinstance(label, str) and PERIOD_LABEL_RE.match(label) is not None


def period_columns(df: pd.DataFrame) -> list[str]:
    """Period columns of a statement frame, in the frame's order (edgartools: newest first)."""
    return [str(c) for c in df.columns if is_period_label(c)]


def prior_quarter_label(label: str) -> str | None:
    """``"Q1 2026" -> "Q4 2025"``, ``"Q3 2026" -> "Q2 2026"``; ``None`` for ``FY`` labels."""
    m = PERIOD_LABEL_RE.match(label)
    if not m or m.group(1) == "FY":
        return None
    q, year = int(m.group(1)[1]), int(m.group(2))
    return f"Q4 {year - 1}" if q == 1 else f"Q{q - 1} {year}"


def year_ago_label(label: str) -> str | None:
    """``"Q3 2026" -> "Q3 2025"``, ``"FY 2025" -> "FY 2024"``; ``None`` if not a period label."""
    m = PERIOD_LABEL_RE.match(label)
    if not m:
        return None
    return f"{m.group(1)} {int(m.group(2)) - 1}"


_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def fs_safe_component(name: str) -> str:
    """Filesystem-safe path component for a ticker on every OS.

    Prefixes ``_`` when the part before the first ``.`` is a Windows reserved device name
    (``CON`` -> ``_CON``, ``CON.A`` -> ``_CON.A``); other names are returned unchanged.
    """
    stem = name.split(".", 1)[0].upper()
    return f"_{name}" if stem in _WINDOWS_RESERVED_NAMES else name


# ---------------------------------------------------------------------------
# Float coercion (NaN/inf/pd.NA -> None)
# ---------------------------------------------------------------------------


def coerce_finite(value: Any) -> float | None:
    """Return ``value`` as a finite ``float`` or ``None`` (NaN, inf, ``pd.NA``, ``None``)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool):
        raise ValueError("booleans are not numeric metric values")
    if isinstance(value, numbers.Real):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() in {"nan", "none", "null", "n/a"}:
            return None
        f = float(stripped.replace(",", ""))
        return f if math.isfinite(f) else None
    raise ValueError(f"not a numeric value: {value!r}")


OptFloat = Annotated[float | None, BeforeValidator(coerce_finite)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="null", validate_assignment=True)


# ---------------------------------------------------------------------------
# Filings and fetched payloads
# ---------------------------------------------------------------------------

ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
SEC_URL_PREFIX = "https://www.sec.gov/"


class AnalysisWarning(_Model):
    """A non-fatal data-quality issue recorded instead of guessing or defaulting values."""

    source: WarningSource
    code: str = Field(description="Stable snake_case identifier, e.g. 'missing_line_item'.")
    message: str
    severity: WarningSeverity = Field(
        default="warning",
        description=(
            "'warning' = a data-quality gap the analysis must acknowledge; 'info' = a benign "
            "note (e.g. no transcript supplied, dividends not reported)."
        ),
    )

    def __str__(self) -> str:
        return f"[{self.source}:{self.code}] {self.message}"


class FilingRef(_Model):
    ticker: str
    cik: int
    company_name: str
    form: str = Field(description="SEC form type as filed, e.g. '10-Q', '10-K', '8-K', '10-Q/A'.")
    filing_date: date
    period_of_report: date | None = None
    accession_number: str = Field(description="Dashed form, e.g. '0000002488-26-000191'.")
    sec_url: str = Field(description="Filing index page on www.sec.gov (always resolvable).")
    primary_document_url: str | None = None
    fiscal_period_label: str | None = Field(
        default=None, description="Matching statement column label, e.g. 'Q3 2026' or 'FY 2025'."
    )

    @field_validator("ticker")
    @classmethod
    def _upper_ticker(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("ticker must be non-empty")
        return v

    @field_validator("accession_number")
    @classmethod
    def _check_accession(cls, v: str) -> str:
        if not ACCESSION_RE.match(v):
            raise ValueError(f"accession number must look like 0000002488-26-000191, got {v!r}")
        return v

    @field_validator("sec_url", "primary_document_url")
    @classmethod
    def _check_sec_url(cls, v: str | None) -> str | None:
        if v is not None and not v.startswith(SEC_URL_PREFIX):
            raise ValueError(f"SEC URLs must start with {SEC_URL_PREFIX}, got {v!r}")
        return v

    @staticmethod
    def build_index_url(cik: int, accession_number: str) -> str:
        """Deterministic EDGAR filing-index URL (never depends on scraped HTML)."""
        return (
            f"{SEC_URL_PREFIX}Archives/edgar/data/{int(cik)}/"
            f"{accession_number.replace('-', '')}/{accession_number}-index.html"
        )


class StatementRow(_Model):
    concept: str = Field(description="XBRL concept without prefix, e.g. 'GrossProfit'.")
    label: str
    values: dict[str, OptFloat] = Field(description="Period label -> value (None when missing).")


class StatementTable(_Model):
    """JSON-serializable form of one edgartools statement DataFrame (cacheable)."""

    statement: StatementKind
    frequency: Frequency
    periods: list[str] = Field(description="Period labels, newest first.")
    rows: list[StatementRow]

    @field_validator("periods")
    @classmethod
    def _check_periods(cls, v: list[str]) -> list[str]:
        bad = [p for p in v if not is_period_label(p)]
        if bad:
            raise ValueError(f"invalid period labels: {bad}")
        return v

    def to_dataframe(self) -> pd.DataFrame:
        """Canonical *statement frame* consumed by ``metrics``.

        Index: concept (may contain duplicates — consumers take the first non-null value).
        Columns: ``label`` then one float column per period (newest first), NaN where missing.
        """
        records = []
        for row in self.rows:
            record: dict[str, Any] = {"concept": row.concept, "label": row.label}
            for period in self.periods:
                value = row.values.get(period)
                record[period] = float("nan") if value is None else value
            records.append(record)
        df = pd.DataFrame.from_records(records, columns=["concept", "label", *self.periods])
        df = df.set_index("concept")
        for period in self.periods:
            df[period] = pd.to_numeric(df[period], errors="coerce").astype("float64")
        return df

    @classmethod
    def from_dataframe(
        cls, df: pd.DataFrame, *, statement: StatementKind, frequency: Frequency
    ) -> StatementTable:
        """Build from an edgartools ``as_dataframe=True`` statement (concept index + label)."""
        periods = period_columns(df)
        rows: list[StatementRow] = []
        for concept, series in df.iterrows():
            label = series.get("label", concept)
            rows.append(
                StatementRow(
                    concept=str(concept),
                    label=str(label) if label is not None and label == label else str(concept),
                    values={p: coerce_finite(series.get(p)) for p in periods},
                )
            )
        return cls(statement=statement, frequency=frequency, periods=periods, rows=rows)


class FinancialStatements(_Model):
    """Multi-period standardized statements: at least 8 discrete quarters + 3 fiscal years
    (more when the analyzed filing is not the newest, so tables can end at its period)."""

    income_quarterly: StatementTable | None = None
    balance_sheet_quarterly: StatementTable | None = None
    cash_flow_quarterly: StatementTable | None = None
    income_annual: StatementTable | None = None
    balance_sheet_annual: StatementTable | None = None
    cash_flow_annual: StatementTable | None = None
    source: str = "edgartools company facts (standardized XBRL)"


class FilingSections(_Model):
    """Raw (un-normalized) narrative sections of one 10-Q/10-K, keyed by canonical name."""

    filing: FilingRef
    sections: dict[str, str] = Field(
        default_factory=dict,
        description=f"Keys from CANONICAL_SECTIONS {CANONICAL_SECTIONS}; missing sections omitted.",
    )


class EarningsRelease(_Model):
    filing: FilingRef
    items: list[str] = Field(default_factory=list, description="8-K items, e.g. ['2.02', '9.01'].")
    exhibit: str | None = Field(
        default=None, description="Exhibit the text came from, e.g. 'EX-99.1'."
    )
    text: str
    truncated: bool = False


class Transcript(_Model):
    path: str
    text: str
    source: TranscriptSource
    truncated: bool = False


class FetchResult(_Model):
    """Everything ``fetcher`` gathers for one run; cached and fully JSON-serializable."""

    ticker: str
    cik: int
    company_name: str
    form: str = Field(description="Form of the current (analyzed) filing.")
    current: FilingSections
    prior_sequential: FilingSections | None = Field(
        default=None,
        description="10-K: previous 10-K. 10-Q: the immediately preceding 10-Q (same form type).",
    )
    prior_year: FilingSections | None = Field(
        default=None, description="10-Q only: same fiscal quarter one year earlier, if available."
    )
    statements: FinancialStatements
    earnings_release: EarningsRelease | None = None
    transcript: Transcript | None = None
    warnings: list[AnalysisWarning] = Field(default_factory=list)
    fetched_at: datetime
    from_cache: bool = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class MetricValue(_Model):
    key: str = Field(description="Stable id from METRIC_CATALOG, e.g. 'gross_margin'.")
    name: str
    current: OptFloat = None
    prior_qoq: OptFloat = None
    prior_yoy: OptFloat = None
    qoq_delta: OptFloat = None
    yoy_delta: OptFloat = None
    unit: MetricUnit
    delta_unit: DeltaUnit
    note: str | None = Field(default=None, description="Provenance or why a value is missing.")


class QualityFlag(_Model):
    code: FlagCode
    title: str
    status: FlagStatus
    severity: Severity
    observed: OptFloat = None
    threshold: OptFloat = None
    unit: Literal["bps", "%"] | None = None
    detail: str = Field(description="Plain-English explanation with the exact numbers used.")


class PeriodTableRow(_Model):
    key: str
    name: str
    unit: MetricUnit
    values: list[OptFloat] = Field(description="Aligned with PeriodTable.periods.")


class PeriodTable(_Model):
    periods: list[str] = Field(default_factory=list, description="Newest first.")
    rows: list[PeriodTableRow] = Field(default_factory=list)

    @model_validator(mode="after")
    def _aligned(self) -> PeriodTable:
        for row in self.rows:
            if len(row.values) != len(self.periods):
                raise ValueError(
                    f"row {row.key!r} has {len(row.values)} values for {len(self.periods)} periods"
                )
        return self


class FinancialSummary(_Model):
    period_basis: PeriodBasis
    current_period: str | None = None
    prior_qoq_period: str | None = Field(default=None, description="None on an annual basis.")
    prior_yoy_period: str | None = None
    income: list[MetricValue] = Field(default_factory=list)
    cash_flow: list[MetricValue] = Field(default_factory=list)
    capital_allocation: list[MetricValue] = Field(default_factory=list)
    balance_sheet: list[MetricValue] = Field(default_factory=list)
    quality_flags: list[QualityFlag] = Field(default_factory=list)
    raw_period_table: PeriodTable = Field(
        default_factory=PeriodTable,
        description=(
            "Key line items for up to 8 discrete quarters ending at the analyzed period, "
            "newest first."
        ),
    )
    annual_period_table: PeriodTable | None = Field(
        default=None,
        description=(
            "Key line items for up to 3 fiscal years ending at or before the analyzed period, "
            "newest first."
        ),
    )
    warnings: list[AnalysisWarning] = Field(default_factory=list)

    def all_metrics(self) -> list[MetricValue]:
        return [*self.income, *self.cash_flow, *self.capital_allocation, *self.balance_sheet]

    def metric(self, key: str) -> MetricValue | None:
        return next((m for m in self.all_metrics() if m.key == key), None)


# ---------------------------------------------------------------------------
# Narrative diff
# ---------------------------------------------------------------------------


class ParagraphDiff(_Model):
    section_name: str
    change_type: ChangeType
    similarity_score: float = Field(ge=0.0, le=1.0, description="0.0 for added/removed.")
    old_text: str | None = None
    new_text: str | None = None
    flagged_topics: list[str] = Field(default_factory=list)
    materiality_score: float = Field(default=0.0, ge=0.0, description="Higher = more material.")
    old_index: int | None = Field(
        default=None, description="Paragraph position in the prior section."
    )
    new_index: int | None = Field(
        default=None, description="Paragraph position in the current section."
    )
    truncated: bool = Field(default=False, description="True if old/new text was clipped for size.")

    @model_validator(mode="after")
    def _texts_match_change_type(self) -> ParagraphDiff:
        if self.change_type == "added" and (self.new_text is None or self.old_text is not None):
            raise ValueError("'added' diffs need new_text and no old_text")
        if self.change_type == "removed" and (self.old_text is None or self.new_text is not None):
            raise ValueError("'removed' diffs need old_text and no new_text")
        if self.change_type == "modified" and (self.old_text is None or self.new_text is None):
            raise ValueError("'modified' diffs need both old_text and new_text")
        return self


class FilingDiffResult(_Model):
    comparison: ComparisonBasis = "sequential"
    current_filing: FilingRef
    prior_filing: FilingRef | None = None
    sections_compared: list[str] = Field(default_factory=list)
    sections_missing: list[str] = Field(default_factory=list)
    diffs: list[ParagraphDiff] = Field(
        default_factory=list, description="Ranked by materiality (desc) and capped."
    )
    diff_counts: dict[str, int] = Field(
        default_factory=dict, description="Count per change_type before capping."
    )
    total_diffs_before_cap: int = 0
    section_counts: dict[str, dict[str, int]] = Field(
        default_factory=dict,
        description=(
            "Section name -> change_type -> count, before capping (every compared section, "
            "all three change types, zeros included)."
        ),
    )
    topic_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Radar topic -> number of diffs (before capping) flagging it.",
    )
    earnings_release_8k_text: str | None = None
    transcript_text: str | None = None
    warnings: list[AnalysisWarning] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


class BundleMetadata(_Model):
    schema_version: str = SCHEMA_VERSION
    tool_version: str
    generated_at: datetime
    ticker: str
    cik: int
    company_name: str
    form: str
    period_basis: PeriodBasis
    current_filing: FilingRef
    prior_sequential_filing: FilingRef | None = None
    prior_year_filing: FilingRef | None = None
    earnings_release_filing: FilingRef | None = None
    transcript_path: str | None = None
    earnings_release_exhibit: str | None = Field(
        default=None, description="Exhibit the 8-K text came from, e.g. 'EX-99.1'."
    )
    earnings_release_truncated: bool = False
    transcript_truncated: bool = False
    radar_topics: list[str] = Field(default_factory=lambda: list(DEFAULT_RADAR_TOPICS))
    max_diffs: int


class AnalysisBundle(_Model):
    """The complete, Claude-readable output of one ``earnings-analyzer build`` run."""

    metadata: BundleMetadata
    financials: FinancialSummary
    filing_diff: FilingDiffResult = Field(
        description=(
            "Primary diff: 10-Q vs preceding 10-Q, or 10-K vs prior 10-K. "
            "Carries the 8-K release and transcript text."
        )
    )
    filing_diff_yoy: FilingDiffResult | None = Field(
        default=None,
        description="10-Q only: vs same quarter of the prior year (no 8-K/transcript text).",
    )
    warnings: list[AnalysisWarning] = Field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)


class ReportArtifacts(_Model):
    bundle_path: Path
    memo_path: Path
    memo_preserved: bool = Field(
        default=False,
        description="True when an existing memo with Claude's analysis was kept (not rewritten).",
    )
