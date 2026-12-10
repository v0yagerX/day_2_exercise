"""Realistic, network-free ``AnalysisBundle`` / ``FetchResult`` builders for Workstream D tests.

Numbers are AMD-like (Q3 2026 10-Q, FY 2025 10-K) and internally consistent: derived metrics
and deltas are computed here from the base line items with the ``models`` conventions, so the
fixtures look exactly like real ``metrics`` / ``diff_engine`` output. Deliberate gaps:
dividends are ``None`` everywhere (AMD pays none), the prior-quarter current ratio and the
year-ago diluted share count are missing (so ``share_dilution`` has insufficient data).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime

from earnings_analyzer.models import (
    CANONICAL_SECTIONS,
    DEFAULT_RADAR_TOPICS,
    FLAG_DILUTION_YOY_PCT,
    FLAG_FCF_CONVERSION_MIN_PCT,
    FLAG_SBC_PCT_REVENUE,
    FLAG_SPREAD_BPS_THRESHOLD,
    METRIC_CATALOG,
    SECTION_MDNA,
    SECTION_RISK_FACTORS,
    AnalysisBundle,
    AnalysisWarning,
    BundleMetadata,
    EarningsRelease,
    FetchResult,
    FilingDiffResult,
    FilingRef,
    FilingSections,
    FinancialStatements,
    FinancialSummary,
    MetricValue,
    ParagraphDiff,
    PeriodTable,
    PeriodTableRow,
    QualityFlag,
    StatementRow,
    StatementTable,
    Transcript,
)

TICKER = "AMD"
CIK = 2488
COMPANY = "ADVANCED MICRO DEVICES INC"
GENERATED_AT = datetime(2026, 11, 5, 14, 3, 7, tzinfo=UTC)
TRANSCRIPT_PATH = "data/transcripts/AMD/2026-11-04_q3_call.txt"

Slots = tuple[float | None, float | None, float | None]  # (current, prior_qoq, prior_yoy)


def filing_ref(
    form: str,
    filing_date: date,
    period_of_report: date | None,
    accession_number: str,
    fiscal_period_label: str | None,
    *,
    primary_document: str | None = None,
) -> FilingRef:
    folder = f"https://www.sec.gov/Archives/edgar/data/{CIK}/{accession_number.replace('-', '')}"
    return FilingRef(
        ticker=TICKER,
        cik=CIK,
        company_name=COMPANY,
        form=form,
        filing_date=filing_date,
        period_of_report=period_of_report,
        accession_number=accession_number,
        sec_url=FilingRef.build_index_url(CIK, accession_number),
        primary_document_url=f"{folder}/{primary_document}" if primary_document else None,
        fiscal_period_label=fiscal_period_label,
    )


CURRENT_10Q = filing_ref(
    "10-Q",
    date(2026, 11, 4),
    date(2026, 9, 26),
    "0000002488-26-000191",
    "Q3 2026",
    primary_document="amd-20260926.htm",
)
PRIOR_10Q = filing_ref(
    "10-Q", date(2026, 8, 5), date(2026, 6, 27), "0000002488-26-000142", "Q2 2026"
)
PRIOR_YEAR_10Q = filing_ref(
    "10-Q", date(2025, 11, 5), date(2025, 9, 27), "0000002488-25-000166", "Q3 2025"
)
RELEASE_8K_Q = filing_ref("8-K", date(2026, 11, 4), date(2026, 11, 4), "0000002488-26-000189", None)
CURRENT_10K = filing_ref(
    "10-K",
    date(2026, 2, 4),
    date(2025, 12, 27),
    "0000002488-26-000012",
    "FY 2025",
    primary_document="amd-20251227.htm",
)
PRIOR_10K = filing_ref(
    "10-K", date(2025, 2, 5), date(2024, 12, 28), "0000002488-25-000012", "FY 2024"
)
RELEASE_8K_K = filing_ref("8-K", date(2026, 2, 3), date(2026, 2, 3), "0000002488-26-000010", None)

# Base line items (raw USD / shares / ratio), (current, prior quarter, same quarter last year).
QUARTERLY_BASE: dict[str, Slots] = {
    "revenue": (10.85e9, 9.92e9, 9.246e9),
    "gross_profit": (5.859e9, 5.26e9, 4.808e9),
    "operating_income": (1.62e9, 1.31e9, 1.27e9),
    "net_income": (1.45e9, 1.18e9, 1.243e9),
    "eps_diluted": (0.88, 0.72, 0.75),
    "operating_cash_flow": (2.31e9, 1.95e9, 1.79e9),
    "capex": (0.31e9, 0.28e9, 0.257e9),
    "sbc": (0.42e9, 0.40e9, 0.36e9),
    "diluted_shares": (1.648e9, 1.641e9, None),
    "dividends": (None, None, None),
    "buybacks": (0.98e9, 0.48e9, 0.80e9),
    "cash_and_st_investments": (7.31e9, 5.87e9, 4.80e9),
    "total_debt": (3.22e9, 3.22e9, 1.72e9),
    "current_ratio": (2.31, None, 2.49),
    "accounts_receivable": (7.10e9, 6.30e9, 4.82e9),
    "inventory": (7.40e9, 6.68e9, 6.53e9),
}
# Fiscal years (current FY 2025, no QoQ, FY 2024).
ANNUAL_BASE: dict[str, Slots] = {
    "revenue": (34.64e9, None, 25.785e9),
    "gross_profit": (17.67e9, None, 12.725e9),
    "operating_income": (3.73e9, None, 1.9e9),
    "net_income": (4.33e9, None, 1.641e9),
    "eps_diluted": (2.65, None, 1.0),
    "operating_cash_flow": (7.71e9, None, 3.041e9),
    "capex": (0.97e9, None, 0.636e9),
    "sbc": (1.6e9, None, 1.407e9),
    "diluted_shares": (1.636e9, None, 1.637e9),
    "dividends": (None, None, None),
    "buybacks": (2.1e9, None, 0.862e9),
    "cash_and_st_investments": (7.31e9, None, 5.131e9),
    "total_debt": (3.22e9, None, 1.721e9),
    "current_ratio": (2.31, None, 2.62),
    "accounts_receivable": (7.6e9, None, 6.192e9),
    "inventory": (7.4e9, None, 5.734e9),
}

NOTES: dict[str, str] = {
    "gross_margin": "Gross profit / revenue x 100.",
    "operating_margin": "Operating income / revenue x 100.",
    "net_margin": "Net income / revenue x 100.",
    "capex": "Stored as a positive cash-outflow magnitude.",
    "free_cash_flow": "Operating cash flow - capex.",
    "fcf_margin": "Free cash flow / revenue x 100.",
    "fcf_conversion": "Free cash flow / net income x 100 (only when net income > 0).",
    "dividends": "No dividends paid reported in any compared period.",
    "net_cash": "Cash & short-term investments - total debt (negative = net debt).",
    "current_ratio": "Current assets / current liabilities; Q2 2026 current liabilities missing.",
}


def _div(a: float | None, b: float | None, scale: float = 1.0) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return a / b * scale


def _sub(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _derive(base: dict[str, Slots]) -> dict[str, Slots]:
    values = dict(base)

    def per_slot(func: Callable[[int], float | None]) -> Slots:
        return (func(0), func(1), func(2))

    def g(key: str, i: int) -> float | None:
        return values[key][i]

    values["gross_margin"] = per_slot(lambda i: _div(g("gross_profit", i), g("revenue", i), 100))
    values["operating_margin"] = per_slot(
        lambda i: _div(g("operating_income", i), g("revenue", i), 100)
    )
    values["net_margin"] = per_slot(lambda i: _div(g("net_income", i), g("revenue", i), 100))
    values["free_cash_flow"] = per_slot(lambda i: _sub(g("operating_cash_flow", i), g("capex", i)))
    values["fcf_margin"] = per_slot(lambda i: _div(g("free_cash_flow", i), g("revenue", i), 100))
    values["fcf_conversion"] = per_slot(
        lambda i: _div(g("free_cash_flow", i), g("net_income", i), 100)
    )
    values["sbc_pct_revenue"] = per_slot(lambda i: _div(g("sbc", i), g("revenue", i), 100))
    values["sbc_pct_fcf"] = per_slot(lambda i: _div(g("sbc", i), g("free_cash_flow", i), 100))
    values["net_cash"] = per_slot(
        lambda i: _sub(g("cash_and_st_investments", i), g("total_debt", i))
    )
    return values


def _delta(cur: float | None, prior: float | None, unit: str) -> float | None:
    if cur is None or prior is None:
        return None
    if unit == "pct":
        return None if prior == 0 else round((cur - prior) / abs(prior) * 100, 4)
    if unit == "bps":
        return round((cur - prior) * 100, 4)
    return round(cur - prior, 4)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _metric_values(base: dict[str, Slots]) -> dict[str, list[MetricValue]]:
    values = _derive(base)
    groups: dict[str, list[MetricValue]] = {
        "income": [],
        "cash_flow": [],
        "capital_allocation": [],
        "balance_sheet": [],
    }
    for spec in METRIC_CATALOG:
        cur, qoq, yoy = values[spec.key]
        groups[spec.group].append(
            MetricValue(
                key=spec.key,
                name=spec.name,
                current=_round(cur),
                prior_qoq=_round(qoq),
                prior_yoy=_round(yoy),
                qoq_delta=_delta(cur, qoq, spec.delta_unit),
                yoy_delta=_delta(cur, yoy, spec.delta_unit),
                unit=spec.unit,
                delta_unit=spec.delta_unit,
                note=NOTES.get(spec.key),
            )
        )
    return groups


def _quality_flags(base: dict[str, Slots], cur_p: str, yoy_p: str) -> list[QualityFlag]:
    v = _derive(base)
    rev_growth = _delta(v["revenue"][0], v["revenue"][2], "pct")
    ar_growth = _delta(v["accounts_receivable"][0], v["accounts_receivable"][2], "pct")
    inv_growth = _delta(v["inventory"][0], v["inventory"][2], "pct")
    assert rev_growth is not None and ar_growth is not None and inv_growth is not None
    ar_spread = round((ar_growth - rev_growth) * 100, 2)
    inv_spread = round((inv_growth - rev_growth) * 100, 2)
    conversion = _round(v["fcf_conversion"][0])
    sbc_rev = _round(v["sbc_pct_revenue"][0])
    ar_status = "triggered" if ar_spread > FLAG_SPREAD_BPS_THRESHOLD else "clear"
    inv_status = "triggered" if inv_spread > FLAG_SPREAD_BPS_THRESHOLD else "clear"
    return [
        QualityFlag(
            code="ar_outpacing_revenue",
            title="Receivables growing faster than revenue",
            status=ar_status,
            severity="critical" if ar_status == "triggered" else "info",
            observed=ar_spread,
            threshold=FLAG_SPREAD_BPS_THRESHOLD,
            unit="bps",
            detail=(
                f"Accounts receivable changed {ar_growth:+.2f}% YoY ({yoy_p} -> {cur_p}) vs "
                f"revenue {rev_growth:+.2f}%: spread {ar_spread:+.0f} bps vs the 500 bps "
                "threshold."
            ),
        ),
        QualityFlag(
            code="inventory_outpacing_revenue",
            title="Inventory growing faster than revenue",
            status=inv_status,
            severity="info",
            observed=inv_spread,
            threshold=FLAG_SPREAD_BPS_THRESHOLD,
            unit="bps",
            detail=(
                f"Inventory changed {inv_growth:+.2f}% YoY vs revenue {rev_growth:+.2f}%: spread "
                f"{inv_spread:+.0f} bps vs the 500 bps threshold. Clear."
            ),
        ),
        QualityFlag(
            code="fcf_conversion_low",
            title="Low free-cash-flow conversion",
            status="clear",
            severity="info",
            observed=conversion,
            threshold=FLAG_FCF_CONVERSION_MIN_PCT,
            unit="%",
            detail=f"{cur_p} free cash flow / net income = {conversion}% vs the 70% minimum.",
        ),
        QualityFlag(
            code="share_dilution",
            title="Share-count dilution",
            status="insufficient_data" if base["diluted_shares"][2] is None else "clear",
            severity="info",
            observed=_delta(base["diluted_shares"][0], base["diluted_shares"][2], "pct"),
            threshold=FLAG_DILUTION_YOY_PCT,
            unit="%",
            detail=(
                f"Insufficient data: diluted weighted-average shares not reported ({yoy_p})."
                if base["diluted_shares"][2] is None
                else "Diluted weighted-average shares roughly flat YoY. Clear."
            ),
        ),
        QualityFlag(
            code="sbc_excessive",
            title="Excessive stock-based compensation",
            status="clear",
            severity="info",
            observed=sbc_rev,
            threshold=FLAG_SBC_PCT_REVENUE,
            unit="%",
            detail=f"{cur_p} stock-based compensation is {sbc_rev}% of revenue. Clear.",
        ),
    ]


def _period_table(periods: list[str], data: dict[str, list[float | None]]) -> PeriodTable:
    """Key line items across ``periods`` (newest first); gross margin derived from the rows."""
    revenue, gross = data["revenue"], data["gross_profit"]
    margins = [_round(_div(g, r, 100)) for g, r in zip(gross, revenue, strict=True)]
    return PeriodTable(
        periods=periods,
        rows=[
            PeriodTableRow(key="revenue", name="Revenue", unit="USD", values=revenue),
            PeriodTableRow(key="gross_profit", name="Gross Profit", unit="USD", values=gross),
            PeriodTableRow(key="gross_margin", name="Gross Margin", unit="%", values=margins),
            PeriodTableRow(
                key="free_cash_flow",
                name="Free Cash Flow (OCF - CapEx)",
                unit="USD",
                values=data["free_cash_flow"],
            ),
            PeriodTableRow(
                key="diluted_shares",
                name="Diluted Weighted Avg. Shares",
                unit="shares",
                values=data["diluted_shares"],
            ),
        ],
    )


# Newest first; Q4 2024 free cash flow and Q3 2025 diluted shares deliberately missing.
QUARTERLY_HISTORY: dict[str, list[float | None]] = {
    "revenue": [10.85e9, 9.92e9, 8.62e9, 10.27e9, 9.246e9, 7.685e9, 7.438e9, 7.658e9],
    "gross_profit": [5.859e9, 5.26e9, 4.57e9, 5.55e9, 4.808e9, 3.059e9, 3.736e9, 3.88e9],
    "free_cash_flow": [2.0e9, 1.67e9, 1.26e9, 2.1e9, 1.533e9, 1.18e9, 0.727e9, None],
    "diluted_shares": [1.648e9, 1.641e9, 1.637e9, 1.639e9, None, 1.632e9, 1.637e9, 1.638e9],
}
ANNUAL_HISTORY: dict[str, list[float | None]] = {
    "revenue": [34.64e9, 25.785e9, 22.68e9],
    "gross_profit": [17.67e9, 12.725e9, 10.46e9],
    "free_cash_flow": [6.74e9, 2.405e9, 1.121e9],
    "diluted_shares": [1.636e9, 1.637e9, 1.625e9],
}


QUARTER_LABELS = [
    "Q3 2026",
    "Q2 2026",
    "Q1 2026",
    "Q4 2025",
    "Q3 2025",
    "Q2 2025",
    "Q1 2025",
    "Q4 2024",
]
YEAR_LABELS = ["FY 2025", "FY 2024", "FY 2023"]

METRICS_WARNING = AnalysisWarning(
    source="metrics",
    code="missing_line_item",
    message="Dividends paid not reported for Q3 2026, Q2 2026, Q3 2025; shown as n/a.",
    severity="info",  # benign: AMD pays no dividend
)
FETCHER_WARNING = AnalysisWarning(
    source="fetcher",
    code="fiscal_period_label_unverified",
    message="Fiscal period label Q3 2026 derived from the period end date (DEI data absent).",
)
DIFF_WARNING = AnalysisWarning(
    source="diff_engine",
    code="section_size_mismatch",
    message=(
        "Risk Factors: current filing has 41 paragraphs vs 3 in the prior filing\n"
        "(prior 10-Q only references the 10-K risk factors)."
    ),
)


def make_financials(form: str = "10-Q") -> FinancialSummary:
    annual = form.startswith("10-K")
    base = ANNUAL_BASE if annual else QUARTERLY_BASE
    cur_p, qoq_p, yoy_p = (
        ("FY 2025", None, "FY 2024") if annual else ("Q3 2026", "Q2 2026", "Q3 2025")
    )
    groups = _metric_values(base)
    return FinancialSummary(
        period_basis="annual" if annual else "quarterly",
        current_period=cur_p,
        prior_qoq_period=qoq_p,
        prior_yoy_period=yoy_p,
        income=groups["income"],
        cash_flow=groups["cash_flow"],
        capital_allocation=groups["capital_allocation"],
        balance_sheet=groups["balance_sheet"],
        quality_flags=_quality_flags(base, cur_p, yoy_p),
        raw_period_table=_period_table(QUARTER_LABELS, QUARTERLY_HISTORY),
        annual_period_table=_period_table(YEAR_LABELS, ANNUAL_HISTORY),
        warnings=[METRICS_WARNING],
    )


# Paragraph texts (Risk Factors / MD&A style) used by the diffs.
_LONG_RISK = (
    "We depend on a limited number of customers for a substantial portion of our Data Center "
    "segment revenue, and the loss of, or a significant reduction in orders from, any of these "
    "customers could materially adversely affect our results of operations. "
) * 12  # ~2,600 chars: the bundle copy is clipped (truncated=True)

SEQUENTIAL_DIFFS: list[ParagraphDiff] = [
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="added",
        similarity_score=0.0,
        new_text=(
            "In October 2026, the U.S. government imposed additional export license "
            "requirements and tariffs on our MI350 Series accelerators shipped to customers in "
            "China, which could adversely affect our Data Center revenue and AI roadmap."
        ),
        flagged_topics=["tariff", "AI"],
        materiality_score=4.8,
        new_index=3,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="modified",
        similarity_score=0.71,
        old_text=(
            "We expect fourth quarter revenue to be "
            "approximately $9.6 billion, plus or minus $300 million."
        ),
        new_text=(
            "For the fourth quarter of 2026 we expect revenue of approximately $11.6 billion, "
            "plus or minus $300 million, and non-GAAP gross margin of approximately 55% |\n"
            "subject to export-license timing."
        ),
        flagged_topics=["guidance", "margin"],
        materiality_score=4.5,
        old_index=12,
        new_index=13,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="modified",
        similarity_score=0.64,
        old_text=_LONG_RISK[:1800],
        new_text=_LONG_RISK[:1800].replace("limited number", "small number"),
        flagged_topics=["customer concentration"],
        materiality_score=4.1,
        old_index=9,
        new_index=10,
        truncated=True,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="removed",
        similarity_score=0.0,
        old_text=(
            "Our MI300 Series accelerators face intense competition from NVIDIA and from "
            "custom silicon developed by our largest customers."
        ),
        flagged_topics=["competition", "AI"],
        materiality_score=3.9,
        old_index=14,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="added",
        similarity_score=0.0,
        new_text=(
            "Data Center segment revenue was $4.9 billion, up 36% year-over-year, driven by "
            "strong demand for AMD Instinct GPUs and 5th Gen AMD EPYC processors (<1% of "
            "revenue from legacy products)."
        ),
        flagged_topics=["AI"],
        materiality_score=3.4,
        new_index=4,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="modified",
        similarity_score=0.58,
        old_text="Inventory was $6.7 billion as of June 27, 2026.",
        new_text="Inventory was $7.4 billion as of September 26, 2026, reflecting the MI350 ramp.",
        flagged_topics=[],
        materiality_score=3.0,
        old_index=20,
        new_index=21,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="added",
        similarity_score=0.0,
        new_text=(
            "Macroeconomic uncertainty, including inflation "
            "and higher interest rates, may reduce PC demand."
        ),
        flagged_topics=["macro"],
        materiality_score=2.8,
        new_index=17,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="removed",
        similarity_score=0.0,
        old_text="Gaming segment revenue declined due to lower semi-custom revenue.",
        flagged_topics=[],
        materiality_score=2.2,
        old_index=7,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="modified",
        similarity_score=0.83,
        old_text="Operating expenses were $2.9 billion compared to $2.6 billion in the prior year.",
        new_text=(
            "Operating expenses were $3.1 billion "
            "compared to $2.7 billion in the prior year period."
        ),
        flagged_topics=[],
        materiality_score=1.9,
        old_index=25,
        new_index=26,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="added",
        similarity_score=0.0,
        new_text="We face aggressive pricing competition in the client CPU market.",
        flagged_topics=["pricing", "competition"],
        materiality_score=1.7,
        new_index=21,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="added",
        similarity_score=0.0,
        new_text=(
            "ELEVENTH-RANKED PARAGRAPH: share repurchases totaled $1.0 billion in the quarter."
        ),
        flagged_topics=[],
        materiality_score=1.2,
        new_index=30,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="removed",
        similarity_score=0.0,
        old_text="TWELFTH-RANKED PARAGRAPH: references to the prior credit agreement covenant.",
        flagged_topics=["covenant"],
        materiality_score=1.0,
        old_index=30,
    ),
]

YOY_DIFFS: list[ParagraphDiff] = [
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="added",
        similarity_score=0.0,
        new_text=(
            "Revenue from AI accelerators more than "
            "doubled compared with the third quarter of 2025."
        ),
        flagged_topics=["AI"],
        materiality_score=3.6,
        new_index=5,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="modified",
        similarity_score=0.66,
        old_text="Tariffs on imported components could increase our costs.",
        new_text=(
            "New tariffs on imported semiconductors and components increased our costs in 2026."
        ),
        flagged_topics=["tariff"],
        materiality_score=3.1,
        old_index=11,
        new_index=12,
    ),
    ParagraphDiff(
        section_name=SECTION_RISK_FACTORS,
        change_type="removed",
        similarity_score=0.0,
        old_text=(
            "We may be unable to complete the ZT Systems acquisition on the expected timeline."
        ),
        flagged_topics=[],
        materiality_score=2.0,
        old_index=19,
    ),
    ParagraphDiff(
        section_name=SECTION_MDNA,
        change_type="added",
        similarity_score=0.0,
        new_text="Restructuring charges of $186 million related to the workforce reduction.",
        flagged_topics=["restructuring"],
        materiality_score=1.8,
        new_index=33,
    ),
]


def _topic_counts(overrides: dict[str, int]) -> dict[str, int]:
    return {topic: overrides.get(topic, 0) for topic in DEFAULT_RADAR_TOPICS}


#: Per-section counts before the cap (sum == diff_counts: 6 added / 4 removed / 7 modified);
#: the 12 retained diffs are 3/2/1 (Risk Factors) and 2/1/3 (MD&A).
SEQUENTIAL_SECTION_COUNTS: dict[str, dict[str, int]] = {
    SECTION_RISK_FACTORS: {"added": 4, "removed": 2, "modified": 2},
    SECTION_MDNA: {"added": 2, "removed": 2, "modified": 5},
}
YOY_SECTION_COUNTS: dict[str, dict[str, int]] = {
    SECTION_RISK_FACTORS: {"added": 0, "removed": 1, "modified": 1},
    SECTION_MDNA: {"added": 2, "removed": 0, "modified": 0},
}


def make_filing_diff(
    *,
    current: FilingRef = CURRENT_10Q,
    prior: FilingRef | None = PRIOR_10Q,
    with_texts: bool = True,
) -> FilingDiffResult:
    """Primary (sequential) diff: 12 retained of 17 found, capped at 12."""
    if prior is None:
        return FilingDiffResult(
            comparison="sequential",
            current_filing=current,
            prior_filing=None,
            sections_missing=list(CANONICAL_SECTIONS),
            diff_counts={"added": 0, "removed": 0, "modified": 0},
            topic_counts=_topic_counts({}),
            warnings=[
                AnalysisWarning(
                    source="diff_engine",
                    code="no_prior_filing",
                    message="No prior filing to compare against.",
                )
            ],
        )
    return FilingDiffResult(
        comparison="sequential",
        current_filing=current,
        prior_filing=prior,
        sections_compared=[SECTION_RISK_FACTORS, SECTION_MDNA],
        sections_missing=[],
        diffs=list(SEQUENTIAL_DIFFS),
        diff_counts={"added": 6, "removed": 4, "modified": 7},
        total_diffs_before_cap=17,
        section_counts={k: dict(v) for k, v in SEQUENTIAL_SECTION_COUNTS.items()},
        topic_counts=_topic_counts(
            {
                "AI": 5,
                "tariff": 3,
                "competition": 3,
                "guidance": 2,
                "macro": 1,
                "margin": 1,
                "pricing": 1,
                "customer concentration": 1,
                "covenant": 1,
            }
        ),
        earnings_release_8k_text=(
            "AMD Reports Third Quarter 2026 Financial Results. Revenue of $10.85 billion, gross "
            "margin of 54%, diluted EPS of $0.88."
            if with_texts
            else None
        ),
        transcript_text=(
            "Lisa Su: Thank you. Q3 was an outstanding quarter, with record Data Center revenue."
            if with_texts
            else None
        ),
        warnings=[DIFF_WARNING],
    )


def make_yoy_diff() -> FilingDiffResult:
    return FilingDiffResult(
        comparison="year_over_year",
        current_filing=CURRENT_10Q,
        prior_filing=PRIOR_YEAR_10Q,
        sections_compared=[SECTION_RISK_FACTORS, SECTION_MDNA],
        diffs=list(YOY_DIFFS),
        diff_counts={"added": 2, "removed": 1, "modified": 1},
        total_diffs_before_cap=4,
        section_counts={k: dict(v) for k, v in YOY_SECTION_COUNTS.items()},
        topic_counts=_topic_counts({"AI": 1, "tariff": 1, "restructuring": 1}),
    )


def make_bundle(
    form: str = "10-Q",
    *,
    with_warnings: bool = True,
    with_transcript: bool = True,
    with_prior_year: bool = True,
    with_release: bool = True,
    max_diffs: int = 12,
) -> AnalysisBundle:
    """A complete bundle: 10-Q (sequential + YoY diffs) or 10-K (annual basis, no YoY diff)."""
    annual = form.startswith("10-K")
    current = CURRENT_10K if annual else CURRENT_10Q
    prior = PRIOR_10K if annual else PRIOR_10Q
    prior_year = None if annual or not with_prior_year else PRIOR_YEAR_10Q
    release = (RELEASE_8K_K if annual else RELEASE_8K_Q) if with_release else None
    financials = make_financials(form)
    filing_diff = make_filing_diff(current=current, prior=prior)
    yoy = make_yoy_diff() if prior_year is not None else None
    warnings = [FETCHER_WARNING, METRICS_WARNING, DIFF_WARNING] if with_warnings else []
    if not with_warnings:
        financials = financials.model_copy(update={"warnings": []})
        filing_diff = filing_diff.model_copy(update={"warnings": []})
    metadata = BundleMetadata(
        tool_version="0.1.0",
        generated_at=GENERATED_AT,
        ticker=TICKER,
        cik=CIK,
        company_name=COMPANY,
        form=current.form,
        period_basis="annual" if annual else "quarterly",
        current_filing=current,
        prior_sequential_filing=prior,
        prior_year_filing=prior_year,
        earnings_release_filing=release,
        transcript_path=TRANSCRIPT_PATH if with_transcript else None,
        earnings_release_exhibit="EX-99.1" if with_release else None,
        max_diffs=max_diffs,
    )
    if not with_transcript:
        filing_diff = filing_diff.model_copy(update={"transcript_text": None})
    if not with_release:
        filing_diff = filing_diff.model_copy(update={"earnings_release_8k_text": None})
    return AnalysisBundle(
        metadata=metadata,
        financials=financials,
        filing_diff=filing_diff,
        filing_diff_yoy=yoy,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# FetchResult (pipeline / CLI inputs)
# ---------------------------------------------------------------------------


def _statement(
    statement: str, frequency: str, periods: list[str], rows: dict[str, tuple[str, list]]
) -> StatementTable:
    return StatementTable(
        statement=statement,  # type: ignore[arg-type]
        frequency=frequency,  # type: ignore[arg-type]
        periods=periods,
        rows=[
            StatementRow(
                concept=concept, label=label, values=dict(zip(periods, values, strict=True))
            )
            for concept, (label, values) in rows.items()
        ],
    )


def make_statements() -> FinancialStatements:
    q = QUARTER_LABELS
    y = YEAR_LABELS
    return FinancialStatements(
        income_quarterly=_statement(
            "income",
            "quarterly",
            q,
            {
                "Revenues": (
                    "Revenue",
                    [10.85e9, 9.92e9, 7.44e9, 10.27e9, 9.246e9, 7.685e9, 7.438e9, 7.658e9],
                ),
                "GrossProfit": (
                    "Gross Profit",
                    [5.859e9, 5.26e9, 3.9e9, 5.6e9, 4.808e9, 3.07e9, 3.74e9, 3.88e9],
                ),
            },
        ),
        balance_sheet_quarterly=_statement(
            "balance_sheet",
            "quarterly",
            q,
            {
                "AccountsReceivableNetCurrent": (
                    "Accounts receivable",
                    [7.1e9, 6.3e9, None, 6.19e9, 4.82e9, 5.1e9, 5.2e9, 6.19e9],
                )
            },
        ),
        cash_flow_quarterly=None,
        income_annual=_statement(
            "income", "annual", y, {"Revenues": ("Revenue", [34.64e9, 25.785e9, 22.68e9])}
        ),
        balance_sheet_annual=None,
        cash_flow_annual=None,
    )


def make_sections(ref: FilingRef, *, quarter_note: str = "") -> FilingSections:
    return FilingSections(
        filing=ref,
        sections={
            SECTION_RISK_FACTORS: (
                "We depend on third-party manufacturers. Tariffs on imported components could "
                f"increase our costs.{quarter_note}"
            ),
            SECTION_MDNA: f"Revenue increased driven by Data Center demand.{quarter_note}",
        },
    )


def make_fetch_result(
    form: str = "10-Q",
    *,
    with_prior_sequential: bool = True,
    with_prior_year: bool = True,
    with_release: bool = True,
    with_transcript: bool = True,
    release_truncated: bool = False,
    transcript_truncated: bool = False,
    warnings: list[AnalysisWarning] | None = None,
) -> FetchResult:
    annual = form.startswith("10-K")
    current = CURRENT_10K if annual else CURRENT_10Q
    if form.endswith("/A"):
        current = current.model_copy(update={"form": form})
    prior = PRIOR_10K if annual else PRIOR_10Q
    release_ref = RELEASE_8K_K if annual else RELEASE_8K_Q
    return FetchResult(
        ticker=TICKER,
        cik=CIK,
        company_name=COMPANY,
        form=current.form,
        current=make_sections(current, quarter_note=" Export controls tightened."),
        prior_sequential=make_sections(prior) if with_prior_sequential else None,
        prior_year=(make_sections(PRIOR_YEAR_10Q) if with_prior_year and not annual else None),
        statements=make_statements(),
        earnings_release=(
            EarningsRelease(
                filing=release_ref,
                items=["2.02", "9.01"],
                exhibit="EX-99.1",
                text="AMD Reports Third Quarter 2026 Financial Results. Revenue of $10.85 billion.",
                truncated=release_truncated,
            )
            if with_release
            else None
        ),
        transcript=(
            Transcript(
                path=TRANSCRIPT_PATH,
                text="Lisa Su: Thank you. Q3 was an outstanding quarter.",
                source="auto_discovered",
                truncated=transcript_truncated,
            )
            if with_transcript
            else None
        ),
        warnings=list(warnings) if warnings is not None else [FETCHER_WARNING],
        fetched_at=datetime(2026, 11, 5, 14, 0, tzinfo=UTC),
        from_cache=False,
    )
