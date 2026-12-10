"""Unit tests for ``earnings_analyzer.metrics`` (network-free, deterministic).

Fixtures mirror the edgartools 6.5 company-facts frames observed live for AMD: concept index,
``label/depth/is_abstract/is_total/section/confidence`` metadata columns, ``*Abstract`` rows,
a duplicate index label, NaN gaps (Q4 diluted shares) and a quarterly balance sheet that
skips the Q4 columns. Values are AMD's reported figures (USD millions in the tables below).
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from earnings_analyzer import metrics
from earnings_analyzer.metrics import (
    PERIOD_TABLE_KEYS,
    abs_change,
    bps_change,
    compute_financial_summary,
    pct_change,
    safe_div,
    summarize_statements,
)
from earnings_analyzer.models import (
    FLAG_SPREAD_BPS_THRESHOLD,
    METRIC_CATALOG,
    FinancialStatements,
    FinancialSummary,
    MetricValue,
    QualityFlag,
    StatementTable,
)

NAN = float("nan")
M = 1e6

Q_PERIODS = ["Q3 2026", "Q2 2026", "Q1 2026", "Q4 2025", "Q3 2025", "Q2 2025", "Q1 2025", "Q4 2024"]
# The quarterly balance sheet skips Q4 columns (Q4 instant == fiscal year-end balance).
BS_Q_PERIODS = [
    "Q3 2026",
    "Q2 2026",
    "Q1 2026",
    "Q3 2025",
    "Q2 2025",
    "Q1 2025",
    "Q3 2024",
    "Q2 2024",
]
FY_PERIODS = ["FY 2025", "FY 2024", "FY 2023"]

Row = tuple[str, str, list[float] | None, float]

INCOME_Q: list[Row] = [
    (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Total Revenue",
        [13377, 11536, 10253, 10270, 9246, 7685, 7438, 7658],
        M,
    ),
    (
        "CostOfGoodsAndServicesSold",
        "Cost of Revenue",
        [6167, 5333, 4837, 4693, 4466, 4626, 3702, 3776],
        M,
    ),
    ("GrossProfit", "Gross Profit", [7210, 6203, 5416, 5577, 4780, 3059, 3736, 3882], M),
    ("OperatingExpensesAbstract", "Operating expenses:", None, M),
    (
        "ResearchAndDevelopmentExpense",
        "Research and Development Expense",
        [2803, 2528, 2397, 2330, 2139, 1894, 1728, 1712],
        M,
    ),
    (
        "OperatingExpenses",
        "Operating Expenses",
        [4378, 4213, 3940, 3825, 3510, 3193, 2930, 3011],
        M,
    ),
    (
        "SellingGeneralAndAdministrativeExpense",
        "Selling, General and Administrative Expense",
        [1298, 1401, 1253, 1198, 1069, 991, 886, 781],
        M,
    ),
    (
        "OperatingIncomeLoss",
        "Operating Income (Loss)",
        [2832, 1990, 1476, 1752, 1270, -134, 806, 871],
        M,
    ),
    (
        "IncomeTaxExpenseBenefit",
        "Income Tax Expense (Benefit)",
        [-555, 252, 238, 455, 153, -834, 123, 419],
        M,
    ),
    (
        "NetIncomeLoss",
        "Net Income (Loss) Attributable to Parent",
        [2428, 2297, 1383, 1511, 1243, 872, 709, 482],
        M,
    ),
    (
        "EarningsPerShareBasic",
        "Earnings Per Share, Basic",
        [1.48, 1.40, 0.85, 0.9304187, 0.76, 0.54, 0.44, 0.2975309],
        1.0,
    ),
    (
        "EarningsPerShareDiluted",
        "Earnings Per Share, Diluted",
        [1.46, 1.38, 0.84, 0.9235941320293398, 0.75, 0.54, 0.44, 0.2944410507025046],
        1.0,
    ),
    (
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "Weighted Average Number of Shares Outstanding, Basic",
        [1636, 1632, 1631, NAN, 1626, 1623, 1620, NAN],
        M,
    ),
    (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "Weighted Average Number of Shares Outstanding, Diluted",
        [1661, 1659, 1650, NAN, 1641, 1630, 1626, NAN],
        M,
    ),
    ("AdditionalItems", "Additional Financial Items", None, M),
]

BALANCE_Q: list[Row] = [
    ("AssetsAbstract", "ASSETS", None, M),
    ("Assets", "Assets", [94812, 84464, 79642, 76891, 74820, 71550, 69636, 67886], M),
    ("Goodwill", "Goodwill", [25470, 25470, 25344, 25083, 25083, 24839, 24839, 24262], M),
    ("AssetsCurrentAbstract", "Current assets:", None, M),
    (
        "CashAndCashEquivalentsAtCarryingValue",
        "Cash and Cash Equivalents, at Carrying Value",
        [7404, 5086, 5585, 4808, 4442, 6049, 3897, 4113],
        M,
    ),
    (
        "AccountsReceivableNetCurrent",
        "Accounts Receivable, after Allowance for Credit Loss, Current",
        [9209, 7281, 6035, 6201, 5115, 5443, 7241, 5749],
        M,
    ),
    ("InventoryNet", "Inventory, Net", [11463, 8468, 8045, 7313, 6677, 6416, 5374, 4991], M),
    (
        "AssetsCurrent",
        "Assets, Current",
        [39471, 31522, 28628, 27000, 24519, 21595, 18735, 17465],
        M,
    ),
    ("LiabilitiesCurrentAbstract", "Current liabilities:", None, M),
    (
        "LiabilitiesCurrent",
        "Liabilities, Current",
        [14486, 12081, 10506, 11700, 9843, 7703, 7500, 6195],
        M,
    ),
    (
        "OperatingLeaseLiabilityNoncurrent",
        "Operating Lease, Liability, Noncurrent",
        [1837, 1050, 647, 650, 668, 567, 518, 526],
        M,
    ),
    (
        "LongTermDebtNoncurrent",
        "Long-term Debt, Excluding Current Maturities",
        [7079, 2351, 2350, 2347, 3218, 3217, 1720, 1719],
        M,
    ),
    (
        "StockholdersEquity",
        "Stockholders' Equity Attributable to Parent",
        [68389, 67224, 64462, 60790, 59665, 57881, 56985, 56538],
        M,
    ),
    ("AdditionalItems", "Additional Financial Items", None, M),
    (
        "LongTermDebtCurrent",
        "Long-term Debt, Current Maturities",
        [0, 875, 874, 873, NAN, NAN, 0, 0],
        M,
    ),
    ("ShortTermBorrowings", "Short-term Debt", [NAN, NAN, NAN, NAN, NAN, 947, 0, 0], M),
    (
        "ShortTermInvestments",
        "Short-term Investments",
        [8372, 8025, 6762, 2435, 1425, 1261, 647, 1227],
        M,
    ),
]

CASH_FLOW_Q: list[Row] = [
    (
        "NetCashProvidedByUsedInOperatingActivitiesAbstract",
        "Cash flows from operating activities:",
        None,
        M,
    ),
    # Duplicate index label (seen live): the first copy has a NaN gap in Q1 2025.
    (
        "NetCashProvidedByUsedInOperatingActivities",
        "Net Cash Provided by (Used in) Operating Activities",
        [1202, 2366, 2955, 2600, 2159, 2011, NAN, 1299],
        M,
    ),
    (
        "ShareBasedCompensation",
        "Share-based Payment Arrangement, Noncash Expense",
        [523, 503, 487, 486, 419, 369, 364, 339],
        M,
    ),
    (
        "IncreaseDecreaseInAccountsReceivable",
        "Increase (Decrease) in Accounts Receivable",
        [1928, 1246, -280, 114, 1085, -330, -748, -96],
        M,
    ),
    (
        "IncreaseDecreaseInInventories",
        "Increase (Decrease) in Inventories",
        [2995, 423, 125, 610, 636, 261, 682, 362],
        M,
    ),
    (
        "NetCashProvidedByUsedInOperatingActivities",
        "Net Cash Provided by (Used in) Operating Activities",
        [1202, 2366, 2955, 2600, 2159, 2011, 939, 1299],
        M,
    ),
    (
        "NetCashProvidedByUsedInInvestingActivitiesAbstract",
        "Cash flows from investing activities:",
        None,
        M,
    ),
    (
        "NetCashProvidedByUsedInInvestingActivities",
        "Net Cash Provided by (Used in) Investing Activities",
        [-1243, -2850, -2565, -1541, -1337, -2298, -357, -1214],
        M,
    ),
    (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "Payments to Acquire Property, Plant, and Equipment",
        [648, 808, 389, 222, 258, 282, 212, 208],
        M,
    ),
    (
        "PaymentsForRepurchaseOfCommonStock",
        "Payments for Repurchase of Common Stock",
        [0, 0, 221, 0, 89, 478, 749, 256],
        M,
    ),
    (
        "NetCashProvidedByUsedInFinancingActivities",
        "Net Cash Provided by (Used in) Financing Activities",
        [2348, -15, -350, -328, -450, -1319, 1666, -171],
        M,
    ),
    ("AdditionalItems", "Additional Financial Items", None, M),
    (
        "AllocatedShareBasedCompensationExpense",
        "Share-based Payment Arrangement, Expense",
        [523, 503, 487, 486, 419, 369, 364, 339],
        M,
    ),
    ("Goodwill", "Goodwill", [25470, 25470, 25344, NAN, 25083, 25083, 24839, NAN], M),
    (
        "NetIncomeLoss",
        "Net Income (Loss) Attributable to Parent",
        [2428, 2297, 1383, 1511, 1243, 872, 709, 482],
        M,
    ),
]

INCOME_FY: list[Row] = [
    (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Total Revenue",
        [34639, 25785, 22680],
        M,
    ),
    ("CostOfGoodsAndServicesSold", "Cost of Revenue", [17487, 13060, 12220], M),
    ("GrossProfit", "Gross Profit", [17152, 12725, 10460], M),
    ("OperatingExpensesAbstract", "Operating expenses:", None, M),
    ("OperatingIncomeLoss", "Operating Income (Loss)", [3694, 1900, 401], M),
    ("NetIncomeLoss", "Net Income (Loss) Attributable to Parent", [4335, 1641, 854], M),
    ("EarningsPerShareDiluted", "Earnings Per Share, Diluted", [2.65, 1.00, 0.53], 1.0),
    (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "Weighted Average Number of Shares Outstanding, Diluted",
        [1636, 1637, 1625],
        M,
    ),
]

BALANCE_FY: list[Row] = [
    ("AssetsAbstract", "ASSETS", None, M),
    (
        "CashAndCashEquivalentsAtCarryingValue",
        "Cash and Cash Equivalents, at Carrying Value",
        [5539, 3787, 3933],
        M,
    ),
    (
        "AccountsReceivableNetCurrent",
        "Accounts Receivable, after Allowance for Credit Loss, Current",
        [6315, 6192, 5376],
        M,
    ),
    ("InventoryNet", "Inventory, Net", [7920, 5734, 4351], M),
    ("AssetsCurrent", "Assets, Current", [26947, 19049, 16768], M),
    ("LiabilitiesCurrent", "Liabilities, Current", [9455, 7281, 6689], M),
    (
        "LongTermDebtNoncurrent",
        "Long-term Debt, Excluding Current Maturities",
        [2348, 1721, 1717],
        M,
    ),
    ("LongTermDebtCurrent", "Long-term Debt, Current Maturities", [874, 0, NAN], M),
    # Live quirk: the FY 2025 "Short-term Debt" equals the current maturities (same $874M).
    ("ShortTermBorrowings", "Short-term Debt", [874, 0, 751], M),
    ("ShortTermInvestments", "Short-term Investments", [5013, 1345, 1840], M),
]

CASH_FLOW_FY: list[Row] = [
    (
        "NetCashProvidedByUsedInOperatingActivitiesAbstract",
        "Cash flows from operating activities:",
        None,
        M,
    ),
    (
        "ShareBasedCompensation",
        "Share-based Payment Arrangement, Noncash Expense",
        [1638, 1407, 1384],
        M,
    ),
    (
        "NetCashProvidedByUsedInOperatingActivities",
        "Net Cash Provided by (Used in) Operating Activities",
        [7709, 3041, 1667],
        M,
    ),
    (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "Payments to Acquire Property, Plant, and Equipment",
        [974, 636, 546],
        M,
    ),
    (
        "PaymentsForRepurchaseOfCommonStock",
        "Payments for Repurchase of Common Stock",
        [1316, 862, 985],
        M,
    ),
]

TOTAL_CONCEPTS = {"GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "Assets", "AssetsCurrent"}


def build_frame(rows: list[Row], periods: list[str]) -> pd.DataFrame:
    """An edgartools-shaped statement frame (concept index + metadata + period columns)."""
    records = []
    for concept, label, values, scale in rows:
        abstract = values is None
        record: dict[str, object] = {
            "concept": concept,
            "label": label,
            "depth": 0 if abstract else 1,
            "is_abstract": abstract,
            "is_total": concept in TOTAL_CONCEPTS,
            "section": None,
            "confidence": 1.0,
        }
        for i, period in enumerate(periods):
            raw = NAN if values is None else values[i]
            record[period] = raw if math.isnan(raw) else raw * scale
        records.append(record)
    return pd.DataFrame.from_records(records).set_index("concept")


def set_value(df: pd.DataFrame, concept: str, period: str, value: float) -> None:
    """Set ``value`` in every row labelled ``concept`` (duplicates included)."""
    col = df.columns.get_loc(period)
    for i, idx in enumerate(df.index):
        if idx == concept:
            df.iat[i, col] = value


@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    return {
        "income": build_frame(INCOME_Q, Q_PERIODS),
        "balance_sheet": build_frame(BALANCE_Q, BS_Q_PERIODS),
        "cash_flow": build_frame(CASH_FLOW_Q, Q_PERIODS),
        "annual_income": build_frame(INCOME_FY, FY_PERIODS),
        "annual_balance_sheet": build_frame(BALANCE_FY, FY_PERIODS),
        "annual_cash_flow": build_frame(CASH_FLOW_FY, FY_PERIODS),
    }


def run(frames: dict[str, pd.DataFrame], **kwargs: object) -> FinancialSummary:
    return compute_financial_summary(
        frames.get("income"),
        frames.get("balance_sheet"),
        frames.get("cash_flow"),
        annual_income=frames.get("annual_income"),
        annual_balance_sheet=frames.get("annual_balance_sheet"),
        annual_cash_flow=frames.get("annual_cash_flow"),
        **kwargs,  # type: ignore[arg-type]
    )


def metric(summary: FinancialSummary, key: str) -> MetricValue:
    found = summary.metric(key)
    assert found is not None, key
    return found


def flag(summary: FinancialSummary, code: str) -> QualityFlag:
    return next(f for f in summary.quality_flags if f.code == code)


def warning_codes(summary: FinancialSummary) -> list[str]:
    return [w.code for w in summary.warnings]


def warnings_with(summary: FinancialSummary, code: str, text: str) -> list[str]:
    return [w.message for w in summary.warnings if w.code == code and text in w.message]


def r4(value: float) -> float:
    return round(value, 4)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_safe_div(self) -> None:
        assert safe_div(10, 4) == 2.5
        assert safe_div(0, 5) == 0.0
        assert safe_div(1, 0) is None
        assert safe_div(None, 5) is None
        assert safe_div(5, None) is None
        assert safe_div(NAN, 5) is None
        assert safe_div(5, NAN) is None
        assert safe_div(float("inf"), 5) is None

    def test_pct_change_uses_abs_prior(self) -> None:
        assert pct_change(110, 100) == 10.0
        assert pct_change(90, 100) == -10.0
        # Loss to profit: denominator is abs(prior), so the change is positive.
        assert pct_change(1270, -134) == r4((1270 + 134) / 134 * 100)
        assert pct_change(-200, -100) == -100.0
        assert pct_change(13377, 11536) == r4((13377 - 11536) / 11536 * 100)

    def test_pct_change_missing_or_zero_prior(self) -> None:
        assert pct_change(5, 0) is None
        assert pct_change(None, 5) is None
        assert pct_change(5, None) is None
        assert pct_change(NAN, 5) is None
        assert pct_change(0, 5) == -100.0

    def test_pct_change_ndigits(self) -> None:
        assert pct_change(2, 3, ndigits=None) == pytest.approx(-100 / 3, abs=1e-12)
        assert pct_change(2, 3) == -33.3333

    def test_bps_change(self) -> None:
        assert bps_change(53.9, 52.7) == 120.0
        assert bps_change(10.0, 12.5) == -250.0
        assert bps_change(None, 12.5) is None
        assert bps_change(12.5, NAN) is None

    def test_abs_change(self) -> None:
        assert abs_change(2.72, 2.60) == 0.12
        assert abs_change(None, 1.0) is None


# ---------------------------------------------------------------------------
# Catalog, periods, core values
# ---------------------------------------------------------------------------


class TestCatalogAndPeriods:
    def test_every_catalog_metric_once_in_order(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        assert [m.key for m in summary.all_metrics()] == [s.key for s in METRIC_CATALOG]
        for group in ("income", "cash_flow", "capital_allocation", "balance_sheet"):
            expected = [s.key for s in METRIC_CATALOG if s.group == group]
            assert [m.key for m in getattr(summary, group)] == expected
        for spec in METRIC_CATALOG:
            m = metric(summary, spec.key)
            assert (m.name, m.unit, m.delta_unit) == (spec.name, spec.unit, spec.delta_unit)

    def test_catalog_complete_even_without_any_data(self) -> None:
        summary = compute_financial_summary(None, None, None)
        assert [m.key for m in summary.all_metrics()] == [s.key for s in METRIC_CATALOG]
        assert all(m.current is None for m in summary.all_metrics())
        assert [f.status for f in summary.quality_flags] == ["insufficient_data"] * 5
        assert summary.current_period is None
        assert "no_statement_data" in warning_codes(summary)
        assert summary.raw_period_table.periods == []
        assert summary.annual_period_table is None

    def test_quarterly_periods_by_label(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        assert summary.period_basis == "quarterly"
        assert (summary.current_period, summary.prior_qoq_period, summary.prior_yoy_period) == (
            "Q3 2026",
            "Q2 2026",
            "Q3 2025",
        )

    def test_periods_use_labels_not_column_positions(self, frames: dict[str, pd.DataFrame]) -> None:
        # Shuffle the column order: label arithmetic must still find the right periods.
        for key in ("income", "cash_flow"):
            df = frames[key]
            meta = [c for c in df.columns if c not in Q_PERIODS]
            frames[key] = df[meta + list(reversed(Q_PERIODS))]
        summary = run(frames, current_period="Q3 2026")
        revenue = metric(summary, "revenue")
        assert (revenue.current, revenue.prior_qoq, revenue.prior_yoy) == (
            13377 * M,
            11536 * M,
            9246 * M,
        )

    def test_q1_prior_quarter_is_q4_of_previous_year(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, current_period="Q1 2026")
        assert summary.prior_qoq_period == "Q4 2025"
        assert summary.prior_yoy_period == "Q1 2025"
        revenue = metric(summary, "revenue")
        assert revenue.current == 10253 * M
        assert revenue.prior_qoq == 10270 * M
        assert revenue.prior_yoy == 7438 * M
        assert revenue.qoq_delta == r4((10253 - 10270) / 10270 * 100)

    def test_current_period_absent_warns_and_falls_back(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        summary = run(frames, current_period="Q4 2026")
        assert summary.current_period == "Q3 2026"
        assert summary.prior_qoq_period == "Q2 2026"
        messages = warnings_with(summary, "period_not_found", "'Q4 2026'")
        assert len(messages) == 1
        assert "'Q3 2026'" in messages[0]
        assert metric(summary, "revenue").current == 13377 * M

    def test_fy_label_on_quarterly_basis_falls_back(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, current_period="FY 2025")
        assert summary.current_period == "Q3 2026"
        assert warnings_with(summary, "period_not_found", "'FY 2025'")

    def test_missing_prior_period_column_warns(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(columns=["Q2 2026"])
        summary = run(frames)
        ocf = metric(summary, "operating_cash_flow")
        assert ocf.prior_qoq is None and ocf.qoq_delta is None
        assert ocf.yoy_delta == r4((1202 - 2159) / 2159 * 100)
        assert warnings_with(summary, "period_not_found", "Q2 2026 (prior quarter period)")
        assert "Q2 2026 not in the quarterly cash flow statement" in (ocf.note or "")
        # Missing period columns are not double-reported as missing line items.
        assert not warnings_with(summary, "missing_line_item", "Q2 2026")


class TestIncomeMetrics:
    def test_revenue_growth(self, frames: dict[str, pd.DataFrame]) -> None:
        revenue = metric(run(frames), "revenue")
        assert revenue.current == 13_377_000_000.0
        assert revenue.qoq_delta == r4((13377 - 11536) / 11536 * 100) == 15.9587
        assert revenue.yoy_delta == r4((13377 - 9246) / 9246 * 100) == 44.6788
        assert revenue.unit == "USD" and revenue.delta_unit == "pct"
        assert revenue.note == "Source: RevenueFromContractWithCustomerExcludingAssessedTax."

    def test_operating_income_and_eps_yoy(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        assert metric(summary, "operating_income").yoy_delta == r4((2832 - 1270) / 1270 * 100)
        eps = metric(summary, "eps_diluted")
        assert (eps.current, eps.prior_qoq, eps.prior_yoy) == (1.46, 1.38, 0.75)
        assert eps.yoy_delta == r4((1.46 - 0.75) / 0.75 * 100)

    def test_margins_and_exact_bps_deltas(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        gm_cur, gm_qoq, gm_yoy = 7210 / 13377 * 100, 6203 / 11536 * 100, 4780 / 9246 * 100
        gm = metric(summary, "gross_margin")
        assert gm.current == r4(gm_cur) == 53.8985
        assert gm.prior_qoq == r4(gm_qoq) == 53.7708
        assert gm.prior_yoy == r4(gm_yoy) == 51.698
        assert gm.qoq_delta == r4((gm_cur - gm_qoq) * 100) == 12.7678
        assert gm.yoy_delta == r4((gm_cur - gm_yoy) * 100) == 220.0451
        assert gm.unit == "%" and gm.delta_unit == "bps"

        om_cur, om_qoq, om_yoy = 2832 / 13377 * 100, 1990 / 11536 * 100, 1270 / 9246 * 100
        om = metric(summary, "operating_margin")
        assert om.current == r4(om_cur) == 21.1707
        assert om.qoq_delta == r4((om_cur - om_qoq) * 100)
        assert om.yoy_delta == r4((om_cur - om_yoy) * 100)

        nm_cur, nm_qoq, nm_yoy = 2428 / 13377 * 100, 2297 / 11536 * 100, 1243 / 9246 * 100
        nm = metric(summary, "net_margin")
        assert nm.current == r4(nm_cur) == 18.1506
        assert nm.qoq_delta == r4((nm_cur - nm_qoq) * 100) == -176.1024
        assert nm.yoy_delta == r4((nm_cur - nm_yoy) * 100)

    def test_gross_profit_derived_when_not_reported(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["income"] = frames["income"].drop(index="GrossProfit")
        summary = run(frames)
        gp = metric(summary, "gross_profit")
        assert gp.current == (13377 - 6167) * M
        assert gp.prior_yoy == (9246 - 4466) * M
        assert "derived" in (gp.note or "")
        assert "CostOfGoodsAndServicesSold" in (gp.note or "")
        assert metric(summary, "gross_margin").current == r4((13377 - 6167) / 13377 * 100)
        assert not warnings_with(summary, "missing_line_item", "Gross profit")

    def test_gross_profit_missing_and_not_derivable(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["income"] = frames["income"].drop(
            index=["GrossProfit", "CostOfGoodsAndServicesSold"]
        )
        summary = run(frames)
        assert metric(summary, "gross_profit").current is None
        assert metric(summary, "gross_margin").current is None
        assert len(warnings_with(summary, "missing_line_item", "Gross profit")) == 1

    def test_revenue_label_fallback(self, frames: dict[str, pd.DataFrame]) -> None:
        income = frames["income"].rename(
            index={"RevenueFromContractWithCustomerExcludingAssessedTax": "AcmeNetRevenue"}
        )
        income.loc["AcmeNetRevenue", "label"] = "Net revenue"
        frames["income"] = income
        revenue = metric(run(frames), "revenue")
        assert revenue.current == 13377 * M
        assert "AcmeNetRevenue (label match 'Net revenue')" in (revenue.note or "")
        assert "label fallback" in (revenue.note or "")

    def test_capex_label_fallback_and_concept_remark(self, frames: dict[str, pd.DataFrame]) -> None:
        cf = frames["cash_flow"].rename(
            index={"PaymentsToAcquirePropertyPlantAndEquipment": "AcmePurchasesOfPPE"}
        )
        cf.loc["AcmePurchasesOfPPE", "label"] = "Purchases of property and equipment"
        frames["cash_flow"] = cf
        income = frames["income"].rename(index={"NetIncomeLoss": "ProfitLoss"})
        frames["income"] = income
        summary = run(frames)
        assert metric(summary, "capex").current == 648 * M
        assert "label match 'Purchases of property and equipment'" in (
            metric(summary, "capex").note or ""
        )
        net_income = metric(summary, "net_income")
        assert net_income.current == 2428 * M
        assert "noncontrolling interests" in (net_income.note or "")

    def test_label_fallback_is_conservative(self, frames: dict[str, pd.DataFrame]) -> None:
        income = frames["income"].rename(
            index={"RevenueFromContractWithCustomerExcludingAssessedTax": "AcmeSegmentRevenue"}
        )
        income.loc["AcmeSegmentRevenue", "label"] = "Revenue from data center segment"
        frames["income"] = income
        summary = run(frames)
        assert metric(summary, "revenue").current is None
        assert len(warnings_with(summary, "missing_line_item", "Revenue not found")) == 1

    def test_q4_eps_is_kept_unrounded_and_annotated(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, current_period="Q1 2026")
        eps = metric(summary, "eps_diluted")
        assert eps.prior_qoq == 0.9235941320293398  # reported raw values are never rounded
        assert "derived by edgartools" in (eps.note or "")


class TestCashFlowMetrics:
    def test_fcf_and_conversion(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        assert metric(summary, "operating_cash_flow").current == 1202 * M
        capex = metric(summary, "capex")
        assert capex.current == 648 * M
        assert "PaymentsToAcquirePropertyPlantAndEquipment" in (capex.note or "")
        fcf = metric(summary, "free_cash_flow")
        assert (fcf.current, fcf.prior_qoq, fcf.prior_yoy) == (554 * M, 1558 * M, 1901 * M)
        assert fcf.yoy_delta == r4((554 - 1901) / 1901 * 100)
        assert metric(summary, "fcf_margin").current == r4(554 / 13377 * 100)
        conversion = metric(summary, "fcf_conversion")
        assert conversion.current == r4(554 / 2428 * 100)
        assert conversion.yoy_delta == r4((554 / 2428 * 100 - 1901 / 1243 * 100) * 100)

    def test_negative_fcf(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["cash_flow"], "PaymentsToAcquirePropertyPlantAndEquipment", "Q3 2026", 2000 * M
        )
        summary = run(frames)
        fcf = metric(summary, "free_cash_flow")
        assert fcf.current == (1202 - 2000) * M
        assert fcf.yoy_delta == r4((-798 - 1901) / 1901 * 100)
        assert metric(summary, "fcf_margin").current == r4(-798 / 13377 * 100)
        assert metric(summary, "fcf_conversion").current == r4(-798 / 2428 * 100)
        sbc_fcf = metric(summary, "sbc_pct_fcf")
        assert sbc_fcf.current is None
        assert "not meaningful: free cash flow <= 0" in (sbc_fcf.note or "")
        assert sbc_fcf.prior_yoy == r4(419 / 1901 * 100)
        assert sbc_fcf.yoy_delta is None

    def test_missing_capex_is_never_zero_filled(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(
            index="PaymentsToAcquirePropertyPlantAndEquipment"
        )
        summary = run(frames)
        assert metric(summary, "operating_cash_flow").current == 1202 * M
        for key in ("capex", "free_cash_flow", "fcf_margin", "fcf_conversion", "sbc_pct_fcf"):
            m = metric(summary, key)
            assert (m.current, m.prior_qoq, m.prior_yoy) == (None, None, None), key
            assert "capital expenditures not reported" in (m.note or ""), key
        capex_warnings = warnings_with(summary, "missing_line_item", "Capital expenditures")
        assert len(capex_warnings) == 1
        assert "Q3 2026, Q2 2026, Q3 2025" in capex_warnings[0]
        assert flag(summary, "fcf_conversion_low").status == "insufficient_data"
        raw = {row.key: row.values for row in summary.raw_period_table.rows}
        assert raw["capex"] == [None] * 8 and raw["free_cash_flow"] == [None] * 8

    def test_capex_negative_sign_uses_magnitude(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["cash_flow"], "PaymentsToAcquirePropertyPlantAndEquipment", "Q3 2026", -648 * M
        )
        summary = run(frames)
        capex = metric(summary, "capex")
        assert capex.current == 648 * M
        assert "negative sign" in (capex.note or "") and "(Q3 2026)" in (capex.note or "")
        assert metric(summary, "free_cash_flow").current == 554 * M

    def test_duplicate_index_takes_first_non_null(self, frames: dict[str, pd.DataFrame]) -> None:
        # First OCF copy is NaN in Q1 2025; the second copy supplies 939.
        summary = run(frames, current_period="Q1 2026")
        assert metric(summary, "operating_cash_flow").prior_yoy == 939 * M
        # When both copies have values, the first one wins.
        cf = frames["cash_flow"]
        first = list(cf.index).index("NetCashProvidedByUsedInOperatingActivities")
        cf.iat[first, cf.columns.get_loc("Q3 2026")] = 1111 * M
        assert metric(run(frames), "operating_cash_flow").current == 1111 * M


class TestCapitalAllocation:
    def test_sbc_metrics(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        sbc = metric(summary, "sbc")
        assert sbc.current == 523 * M
        assert "Source: ShareBasedCompensation." in (sbc.note or "")
        assert metric(summary, "sbc_pct_revenue").current == r4(523 / 13377 * 100)
        assert metric(summary, "sbc_pct_fcf").current == r4(523 / 554 * 100)

    def test_sbc_falls_back_to_allocated_expense(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(index="ShareBasedCompensation")
        sbc = metric(run(frames), "sbc")
        assert sbc.current == 523 * M
        assert "AllocatedShareBasedCompensationExpense" in (sbc.note or "")

    def test_missing_sbc(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(
            index=["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"]
        )
        summary = run(frames)
        for key in ("sbc", "sbc_pct_revenue", "sbc_pct_fcf"):
            assert metric(summary, key).current is None, key
        assert len(warnings_with(summary, "missing_line_item", "Stock-based compensation")) == 1
        sbc_flag = flag(summary, "sbc_excessive")
        assert sbc_flag.status == "insufficient_data" and sbc_flag.severity == "info"

    def test_diluted_shares_and_q4_gap(self, frames: dict[str, pd.DataFrame]) -> None:
        shares = metric(run(frames), "diluted_shares")
        assert shares.current == 1661 * M
        assert shares.yoy_delta == r4((1661 - 1641) / 1641 * 100)
        q1 = run(frames, current_period="Q1 2026")
        shares_q1 = metric(q1, "diluted_shares")
        assert shares_q1.prior_qoq is None and shares_q1.qoq_delta is None
        assert len(warnings_with(q1, "missing_line_item", "Q4 2025")) == 1

    def test_dividends_absent_and_buybacks(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        dividends = metric(summary, "dividends")
        assert dividends.current is None
        assert "not reported" in (dividends.note or "")
        assert not [w for w in summary.warnings if "ividend" in w.message]
        buybacks = metric(summary, "buybacks")
        assert (buybacks.current, buybacks.prior_qoq, buybacks.prior_yoy) == (0.0, 0.0, 89 * M)
        assert buybacks.qoq_delta is None  # prior is 0
        assert "QoQ change undefined (Q2 2026 value is 0)" in (buybacks.note or "")
        assert buybacks.yoy_delta == -100.0

    def test_dividends_reported(self, frames: dict[str, pd.DataFrame]) -> None:
        cf = frames["cash_flow"]
        row = pd.DataFrame(
            [
                {
                    "label": "Dividends paid",
                    "depth": 1,
                    "is_abstract": False,
                    "is_total": False,
                    "section": None,
                    "confidence": 1.0,
                    **{p: -100 * M for p in Q_PERIODS},
                }
            ],
            index=pd.Index(["PaymentsOfDividendsCommonStock"], name="concept"),
        )
        frames["cash_flow"] = pd.concat([cf, row])
        dividends = metric(run(frames), "dividends")
        assert dividends.current == 100 * M  # negative sign -> magnitude
        assert "PaymentsOfDividendsCommonStock" in (dividends.note or "")


class TestBalanceSheet:
    def test_cash_debt_net_cash_ratio(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        cash = metric(summary, "cash_and_st_investments")
        assert cash.current == (7404 + 8372) * M
        assert "CashAndCashEquivalentsAtCarryingValue + ShortTermInvestments" in (cash.note or "")
        debt = metric(summary, "total_debt")
        assert debt.current == (7079 + 0) * M
        assert debt.prior_qoq == (2351 + 875) * M
        assert "operating lease" in (debt.note or "")
        assert (
            "short-term borrowings / commercial paper not in the statement data"
            in (debt.note or "").lower()
        )
        net = metric(summary, "net_cash")
        assert net.current == (7404 + 8372 - 7079) * M
        ratio = metric(summary, "current_ratio")
        assert ratio.current == r4(39471 / 14486)
        assert ratio.qoq_delta == r4(39471 / 14486 - 31522 / 12081)
        assert ratio.unit == "x" and ratio.delta_unit == "abs"
        assert metric(summary, "accounts_receivable").yoy_delta == r4((9209 - 6201) / 6201 * 100)
        assert metric(summary, "inventory").current == 11463 * M

    def test_short_term_borrowings_added_when_distinct(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        summary = run(frames, current_period="Q1 2026")
        # Q1 2025: noncurrent 3,217 + commercial paper 947 (no current maturities reported).
        debt = metric(summary, "total_debt")
        assert debt.prior_yoy == (3217 + 947) * M
        assert (
            "current maturities of long-term debt not in the statement data"
            in (debt.note or "").lower()
        )

    def test_borrowings_equal_to_current_maturities_counted_once(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        summary = run(frames, period_basis="annual")
        debt = metric(summary, "total_debt")
        assert debt.current == (2348 + 874) * M  # not 2348 + 874 + 874
        assert "counted once" in (debt.note or "")
        assert debt.prior_yoy == (1721 + 0 + 0) * M

    def test_long_term_debt_including_current_maturities(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        bs = frames["balance_sheet"].drop(index=["LongTermDebtNoncurrent"])
        bs = bs.rename(index={"LongTermDebtCurrent": "LongTermDebt"})
        bs.loc["LongTermDebt", BS_Q_PERIODS] = [
            x * M for x in [7079, 3226, 3224, 3220, 3218, 3217, 1720, 1719]
        ]
        set_value(bs, "ShortTermBorrowings", "Q3 2026", 500 * M)
        frames["balance_sheet"] = bs
        debt = metric(run(frames), "total_debt")
        assert debt.current == (7079 + 500) * M
        assert "LongTermDebt already includes current maturities" in (debt.note or "")

    def test_debt_current_concept(self, frames: dict[str, pd.DataFrame]) -> None:
        bs = frames["balance_sheet"].rename(index={"LongTermDebtCurrent": "DebtCurrent"})
        set_value(bs, "ShortTermBorrowings", "Q3 2026", 999 * M)  # inside DebtCurrent already
        set_value(bs, "DebtCurrent", "Q3 2026", 1200 * M)
        frames["balance_sheet"] = bs
        debt = metric(run(frames), "total_debt")
        assert debt.current == (7079 + 1200) * M
        assert "DebtCurrent" in (debt.note or "")

    def test_no_debt_reported_is_not_zero(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["balance_sheet"] = frames["balance_sheet"].drop(
            index=["LongTermDebtNoncurrent", "LongTermDebtCurrent", "ShortTermBorrowings"]
        )
        summary = run(frames)
        assert metric(summary, "total_debt").current is None
        assert metric(summary, "net_cash").current is None
        assert len(warnings_with(summary, "missing_line_item", "Long-term debt")) == 1

    def test_net_debt_is_negative(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "LongTermDebtNoncurrent", "Q3 2026", 30000 * M)
        net = metric(run(frames), "net_cash")
        assert net.current == (7404 + 8372 - 30000) * M
        assert net.current is not None and net.current < 0

    def test_cash_only_when_no_short_term_investments(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        frames["balance_sheet"] = frames["balance_sheet"].drop(index="ShortTermInvestments")
        cash = metric(run(frames), "cash_and_st_investments")
        assert cash.current == 7404 * M
        assert "cash and cash equivalents only" in (cash.note or "")

    def test_missing_inventory(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["balance_sheet"] = frames["balance_sheet"].drop(index="InventoryNet")
        frames["annual_balance_sheet"] = frames["annual_balance_sheet"].drop(index="InventoryNet")
        summary = run(frames)
        inventory = metric(summary, "inventory")
        assert (inventory.current, inventory.prior_qoq, inventory.prior_yoy) == (None, None, None)
        assert "inventory not reported" in (inventory.note or "")
        assert len(warnings_with(summary, "missing_line_item", "Inventory not found")) == 1
        inv_flag = flag(summary, "inventory_outpacing_revenue")
        assert inv_flag.status == "insufficient_data"
        assert "inventory not reported" in inv_flag.detail

    def test_q4_balance_falls_back_to_annual_fy_column(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        summary = run(frames, current_period="Q1 2026")
        inventory = metric(summary, "inventory")
        assert inventory.prior_qoq == 7920 * M  # FY 2025 annual balance == Q4 2025 instant
        assert inventory.qoq_delta == r4((8045 - 7920) / 7920 * 100)
        assert "FY 2025 column of the annual balance sheet" in (inventory.note or "")
        cash = metric(summary, "cash_and_st_investments")
        assert cash.prior_qoq == (5539 + 5013) * M
        assert metric(summary, "total_debt").prior_qoq == (2348 + 874) * M
        assert metric(summary, "current_ratio").prior_qoq == r4(26947 / 9455)
        assert not warnings_with(summary, "period_not_found", "Q4 2025")

    def test_q4_balance_without_annual_frame(self, frames: dict[str, pd.DataFrame]) -> None:
        frames.pop("annual_balance_sheet")
        summary = run(frames, current_period="Q1 2026")
        assert metric(summary, "inventory").prior_qoq is None
        assert metric(summary, "inventory").qoq_delta is None
        assert warnings_with(
            summary,
            "period_not_found",
            "Q4 2025 (prior quarter period) is not a column of the quarterly balance sheet",
        )

    def test_q4_current_period_uses_annual_balances(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, current_period="Q4 2025")
        assert (summary.prior_qoq_period, summary.prior_yoy_period) == ("Q3 2025", "Q4 2024")
        ar = metric(summary, "accounts_receivable")
        assert (ar.current, ar.prior_qoq, ar.prior_yoy) == (6315 * M, 6201 * M, 6192 * M)
        assert "Q4 2024 balance taken from the FY 2024 column" in (ar.note or "")
        ar_flag = flag(summary, "ar_outpacing_revenue")
        expected = r4(((6315 - 6192) / 6192 - (10270 - 7658) / 7658) * 100 * 100)
        assert (ar_flag.status, ar_flag.observed) == ("clear", expected)
        # edgartools leaves Q4 weighted-average shares empty: no FY proxy is substituted.
        assert metric(summary, "diluted_shares").current is None
        assert flag(summary, "share_dilution").status == "insufficient_data"
        assert not warnings_with(summary, "period_not_found", "balance sheet")


# ---------------------------------------------------------------------------
# Zero-division safety
# ---------------------------------------------------------------------------


class TestZeroDivision:
    def test_revenue_zero(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["income"], "RevenueFromContractWithCustomerExcludingAssessedTax", "Q3 2026", 0.0
        )
        summary = run(frames)
        revenue = metric(summary, "revenue")
        assert revenue.current == 0.0
        assert revenue.yoy_delta == -100.0
        for key in (
            "gross_margin",
            "operating_margin",
            "net_margin",
            "fcf_margin",
            "sbc_pct_revenue",
        ):
            m = metric(summary, key)
            assert m.current is None and m.qoq_delta is None, key
            assert "not meaningful: revenue <= 0" in (m.note or ""), key
        assert len(warnings_with(summary, "not_meaningful", "Revenue is 0 for Q3 2026")) == 1
        # Spread flags use YoY growth rates, which are still defined (prior revenue > 0).
        assert flag(summary, "ar_outpacing_revenue").status == "triggered"

    def test_prior_zero(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["income"], "RevenueFromContractWithCustomerExcludingAssessedTax", "Q2 2026", 0.0
        )
        summary = run(frames)
        revenue = metric(summary, "revenue")
        assert revenue.prior_qoq == 0.0 and revenue.qoq_delta is None
        assert "QoQ change undefined (Q2 2026 value is 0)" in (revenue.note or "")
        assert metric(summary, "gross_margin").prior_qoq is None

    def test_year_ago_revenue_zero_makes_spread_flags_insufficient(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        set_value(
            frames["income"], "RevenueFromContractWithCustomerExcludingAssessedTax", "Q3 2025", 0.0
        )
        summary = run(frames)
        ar_flag = flag(summary, "ar_outpacing_revenue")
        assert ar_flag.status == "insufficient_data"
        assert "growth undefined" in ar_flag.detail

    def test_net_income_zero(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["income"], "NetIncomeLoss", "Q3 2026", 0.0)
        summary = run(frames)
        assert metric(summary, "net_margin").current == 0.0
        conversion = metric(summary, "fcf_conversion")
        assert conversion.current is None
        assert "not meaningful: net income <= 0" in (conversion.note or "")
        assert metric(summary, "net_income").yoy_delta == -100.0
        fcf_flag = flag(summary, "fcf_conversion_low")
        assert (fcf_flag.status, fcf_flag.severity) == ("clear", "info")
        assert "not applicable: net income not positive" in fcf_flag.detail.lower()

    def test_current_liabilities_zero(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "LiabilitiesCurrent", "Q3 2026", 0.0)
        summary = run(frames)
        assert metric(summary, "current_ratio").current is None
        assert warnings_with(summary, "not_meaningful", "Current liabilities is 0")


# ---------------------------------------------------------------------------
# Quality flags
# ---------------------------------------------------------------------------


class TestQualityFlags:
    def test_all_five_flags_in_order(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames)
        assert [f.code for f in summary.quality_flags] == [
            "ar_outpacing_revenue",
            "inventory_outpacing_revenue",
            "fcf_conversion_low",
            "share_dilution",
            "sbc_excessive",
        ]
        for f in summary.quality_flags:
            assert f.threshold is not None and f.unit in ("bps", "%") and f.detail

    # -- AR vs revenue --------------------------------------------------------

    def test_ar_clear(self, frames: dict[str, pd.DataFrame]) -> None:
        f = flag(run(frames), "ar_outpacing_revenue")
        expected = r4(((9209 - 6201) / 6201 - (13377 - 9246) / 9246) * 100 * 100)
        assert (f.status, f.severity, f.observed) == ("clear", "info", expected)
        assert f.observed == 382.9525
        assert (f.threshold, f.unit) == (FLAG_SPREAD_BPS_THRESHOLD, "bps")
        assert "+382.9525 bps" in f.detail and "$9,209,000,000" in f.detail
        assert "500 bps" in f.detail

    def test_ar_triggered_warning(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "AccountsReceivableNetCurrent", "Q3 2026", 9500 * M)
        f = flag(run(frames), "ar_outpacing_revenue")
        expected = r4(((9500 - 6201) / 6201 - (13377 - 9246) / 9246) * 100 * 100)
        assert 500 < expected < 1000
        assert (f.status, f.severity, f.observed) == ("triggered", "warning", expected)

    def test_ar_triggered_critical(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "AccountsReceivableNetCurrent", "Q3 2026", 10500 * M)
        f = flag(run(frames), "ar_outpacing_revenue")
        assert (f.status, f.severity) == ("triggered", "critical")
        assert f.observed is not None and f.observed > 1000
        assert "critical" in f.detail

    def test_ar_insufficient(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "AccountsReceivableNetCurrent", "Q3 2025", NAN)
        f = flag(run(frames), "ar_outpacing_revenue")
        assert (f.status, f.severity, f.observed) == ("insufficient_data", "info", None)
        assert "accounts receivable not reported (Q3 2025)" in f.detail

    # -- inventory vs revenue -------------------------------------------------

    def test_inventory_triggered_critical(self, frames: dict[str, pd.DataFrame]) -> None:
        f = flag(run(frames), "inventory_outpacing_revenue")
        expected = r4(((11463 - 7313) / 7313 - (13377 - 9246) / 9246) * 100 * 100)
        assert (f.status, f.severity, f.observed) == ("triggered", "critical", expected)
        assert f.observed == 1206.9477

    def test_inventory_triggered_warning(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "InventoryNet", "Q3 2026", 11100 * M)
        f = flag(run(frames), "inventory_outpacing_revenue")
        assert (f.status, f.severity) == ("triggered", "warning")
        assert f.observed == r4(((11100 - 7313) / 7313 - (13377 - 9246) / 9246) * 10000)

    def test_inventory_clear(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["balance_sheet"], "InventoryNet", "Q3 2026", 9000 * M)
        f = flag(run(frames), "inventory_outpacing_revenue")
        assert (f.status, f.severity) == ("clear", "info")
        assert f.observed is not None and f.observed < 0

    def test_inventory_insufficient_when_not_reported(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        frames["balance_sheet"] = frames["balance_sheet"].drop(index="InventoryNet")
        f = flag(run(frames), "inventory_outpacing_revenue")
        assert f.status == "insufficient_data"
        assert "inventory not reported" in f.detail

    # -- FCF conversion -------------------------------------------------------

    def test_fcf_conversion_triggered_critical(self, frames: dict[str, pd.DataFrame]) -> None:
        f = flag(run(frames), "fcf_conversion_low")
        assert (f.status, f.severity) == ("triggered", "critical")
        assert (f.observed, f.threshold, f.unit) == (r4(554 / 2428 * 100), 70.0, "%")
        assert "$554,000,000" in f.detail and "$2,428,000,000" in f.detail

    def test_fcf_conversion_triggered_warning(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["cash_flow"], "NetCashProvidedByUsedInOperatingActivities", "Q3 2026", 2000 * M
        )
        f = flag(run(frames), "fcf_conversion_low")
        assert (f.status, f.severity, f.observed) == (
            "triggered",
            "warning",
            r4((2000 - 648) / 2428 * 100),
        )

    def test_fcf_conversion_clear(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["cash_flow"], "NetCashProvidedByUsedInOperatingActivities", "Q3 2026", 2500 * M
        )
        f = flag(run(frames), "fcf_conversion_low")
        assert (f.status, f.severity, f.observed) == ("clear", "info", r4(1852 / 2428 * 100))

    def test_fcf_conversion_net_loss_is_clear_not_applicable(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        set_value(frames["income"], "NetIncomeLoss", "Q3 2026", -300 * M)
        summary = run(frames)
        f = flag(summary, "fcf_conversion_low")
        assert (f.status, f.severity, f.observed) == ("clear", "info", None)
        assert f.detail.startswith("Not applicable: net income not positive")
        assert "-$300,000,000" in f.detail

    def test_fcf_conversion_insufficient(self, frames: dict[str, pd.DataFrame]) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(
            index="NetCashProvidedByUsedInOperatingActivities"
        )
        f = flag(run(frames), "fcf_conversion_low")
        assert (f.status, f.severity) == ("insufficient_data", "info")
        assert "operating cash flow not reported" in f.detail

    # -- dilution ---------------------------------------------------------------

    def test_dilution_clear(self, frames: dict[str, pd.DataFrame]) -> None:
        f = flag(run(frames), "share_dilution")
        assert (f.status, f.severity, f.observed) == ("clear", "info", 1.2188)
        assert "1,641,000,000 -> Q3 2026 1,661,000,000" in f.detail

    def test_dilution_triggered_warning(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["income"], "WeightedAverageNumberOfDilutedSharesOutstanding", "Q3 2026", 1680 * M
        )
        f = flag(run(frames), "share_dilution")
        assert (f.status, f.severity, f.observed) == (
            "triggered",
            "warning",
            r4((1680 - 1641) / 1641 * 100),
        )

    def test_dilution_triggered_critical(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["income"], "WeightedAverageNumberOfDilutedSharesOutstanding", "Q3 2026", 1720 * M
        )
        f = flag(run(frames), "share_dilution")
        assert (f.status, f.severity) == ("triggered", "critical")

    def test_dilution_insufficient(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["income"], "WeightedAverageNumberOfDilutedSharesOutstanding", "Q3 2026", NAN
        )
        f = flag(run(frames), "share_dilution")
        assert (f.status, f.observed) == ("insufficient_data", None)
        assert "not reported (Q3 2026)" in f.detail

    # -- SBC ----------------------------------------------------------------------

    def test_sbc_triggered_by_fcf_leg(self, frames: dict[str, pd.DataFrame]) -> None:
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.severity) == ("triggered", "warning")
        assert (f.observed, f.threshold) == (r4(523 / 554 * 100), 50.0)
        assert "FCF leg" in f.detail and "3.9097% of revenue" in f.detail

    def test_sbc_triggered_by_revenue_leg(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["cash_flow"], "ShareBasedCompensation", "Q3 2026", 2500 * M)
        set_value(
            frames["cash_flow"], "NetCashProvidedByUsedInOperatingActivities", "Q3 2026", 10000 * M
        )
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.severity) == ("triggered", "warning")
        assert (f.observed, f.threshold) == (r4(2500 / 13377 * 100), 15.0)
        assert "revenue leg" in f.detail

    def test_sbc_triggered_critical(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["cash_flow"], "ShareBasedCompensation", "Q3 2026", 2500 * M)
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.severity) == ("triggered", "critical")

    def test_sbc_clear(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(
            frames["cash_flow"], "NetCashProvidedByUsedInOperatingActivities", "Q3 2026", 2500 * M
        )
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.severity, f.observed, f.threshold) == (
            "clear",
            "info",
            r4(523 / 13377 * 100),
            15.0,
        )
        assert r4(523 / 1852 * 100) == 28.2397 and "28.2397% of free cash flow" in f.detail

    def test_sbc_fcf_leg_skipped_when_fcf_not_positive(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        set_value(
            frames["cash_flow"], "PaymentsToAcquirePropertyPlantAndEquipment", "Q3 2026", 2000 * M
        )
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.observed) == ("clear", r4(523 / 13377 * 100))
        assert "FCF leg not evaluated because free cash flow is not positive" in f.detail

    def test_sbc_insufficient(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["cash_flow"], "ShareBasedCompensation", "Q3 2026", NAN)
        set_value(frames["cash_flow"], "AllocatedShareBasedCompensationExpense", "Q3 2026", NAN)
        f = flag(run(frames), "sbc_excessive")
        assert (f.status, f.severity, f.observed) == ("insufficient_data", "info", None)


# ---------------------------------------------------------------------------
# Annual basis, period tables, statements, serialization
# ---------------------------------------------------------------------------


class TestAnnualBasis:
    def test_annual_basis_has_no_qoq(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, period_basis="annual")
        assert summary.period_basis == "annual"
        assert (summary.current_period, summary.prior_qoq_period, summary.prior_yoy_period) == (
            "FY 2025",
            None,
            "FY 2024",
        )
        for m in summary.all_metrics():
            assert m.prior_qoq is None and m.qoq_delta is None, m.key
        revenue = metric(summary, "revenue")
        assert (revenue.current, revenue.prior_yoy) == (34639 * M, 25785 * M)
        assert revenue.yoy_delta == r4((34639 - 25785) / 25785 * 100)
        gm = metric(summary, "gross_margin")
        assert gm.yoy_delta == r4((17152 / 34639 - 12725 / 25785) * 100 * 100)
        assert metric(summary, "free_cash_flow").current == (7709 - 974) * M
        assert metric(summary, "inventory").current == 7920 * M
        assert flag(summary, "share_dilution").observed == r4((1636 - 1637) / 1637 * 100)

    def test_annual_basis_requested_period(self, frames: dict[str, pd.DataFrame]) -> None:
        summary = run(frames, period_basis="annual", current_period="FY 2024")
        assert (summary.current_period, summary.prior_yoy_period) == ("FY 2024", "FY 2023")
        assert metric(summary, "total_debt").prior_yoy == (1717 + 751) * M
        # FY 2022 is not in the frames -> warning, no fabricated values.
        summary = run(frames, period_basis="annual", current_period="FY 2023")
        assert metric(summary, "revenue").prior_yoy is None
        assert warnings_with(summary, "period_not_found", "FY 2022 (year-ago period)")

    def test_annual_basis_missing_annual_frames(self, frames: dict[str, pd.DataFrame]) -> None:
        for key in ("annual_income", "annual_balance_sheet", "annual_cash_flow"):
            frames.pop(key)
        summary = run(frames, period_basis="annual")
        assert all(m.current is None for m in summary.all_metrics())
        assert warning_codes(summary).count("missing_statement") == 3
        assert summary.annual_period_table is None
        assert summary.raw_period_table.periods == Q_PERIODS

    def test_invalid_period_basis(self, frames: dict[str, pd.DataFrame]) -> None:
        with pytest.raises(ValueError, match="period_basis"):
            run(frames, period_basis="monthly")


class TestPeriodTables:
    def test_raw_period_table(self, frames: dict[str, pd.DataFrame]) -> None:
        table = run(frames).raw_period_table
        assert table.periods == Q_PERIODS
        assert [row.key for row in table.rows] == list(PERIOD_TABLE_KEYS)
        rows = {row.key: row for row in table.rows}
        assert rows["revenue"].values[0] == 13377 * M
        assert rows["gross_margin"].values[0] == 53.8985
        assert rows["gross_margin"].unit == "%"
        assert rows["diluted_shares"].values[3] is None  # Q4 2025 NaN gap
        assert rows["free_cash_flow"].values == [
            (o - c) * M
            for o, c in zip(
                [1202, 2366, 2955, 2600, 2159, 2011, 939, 1299],
                [648, 808, 389, 222, 258, 282, 212, 208],
                strict=True,
            )
        ]
        assert rows["eps_diluted"].values[3] == 0.9235941320293398
        assert rows["operating_margin"].values[5] == r4(-134 / 7685 * 100)
        for row in table.rows:
            assert len(row.values) == len(table.periods)

    def test_annual_period_table(self, frames: dict[str, pd.DataFrame]) -> None:
        table = run(frames).annual_period_table
        assert table is not None
        assert table.periods == FY_PERIODS
        rows = {row.key: row for row in table.rows}
        assert rows["revenue"].values == [34639 * M, 25785 * M, 22680 * M]
        assert rows["sbc"].values == [1638 * M, 1407 * M, 1384 * M]

    def test_no_annual_frames_no_annual_table(self, frames: dict[str, pd.DataFrame]) -> None:
        for key in ("annual_income", "annual_balance_sheet", "annual_cash_flow"):
            frames.pop(key)
        assert run(frames).annual_period_table is None


class TestRobustness:
    def test_missing_cash_flow_statement(self, frames: dict[str, pd.DataFrame]) -> None:
        frames.pop("cash_flow")
        summary = run(frames)
        assert metric(summary, "operating_cash_flow").current is None
        assert metric(summary, "free_cash_flow").current is None
        assert metric(summary, "revenue").current == 13377 * M
        assert warnings_with(summary, "missing_statement", "quarterly cash flow statement")
        assert summary.raw_period_table.periods == Q_PERIODS

    def test_object_dtype_frames_with_none(self, frames: dict[str, pd.DataFrame]) -> None:
        income = frames["income"].astype(object)
        income = income.where(income.notna(), None)
        frames["income"] = income
        summary = run(frames)
        assert metric(summary, "revenue").current == 13377 * M
        assert metric(summary, "diluted_shares").current == 1661 * M

    def test_inputs_not_mutated(self, frames: dict[str, pd.DataFrame]) -> None:
        snapshot = {k: v.copy() for k, v in frames.items()}
        run(frames)
        for key, df in frames.items():
            pd.testing.assert_frame_equal(df, snapshot[key])

    def test_warnings_are_deduplicated_and_from_metrics(
        self, frames: dict[str, pd.DataFrame]
    ) -> None:
        frames["cash_flow"] = frames["cash_flow"].drop(
            index="PaymentsToAcquirePropertyPlantAndEquipment"
        )
        summary = run(frames)
        keys = [(w.code, w.message) for w in summary.warnings]
        assert len(keys) == len(set(keys))
        assert all(w.source == "metrics" for w in summary.warnings)

    def test_json_dump_contains_no_nan(self, frames: dict[str, pd.DataFrame]) -> None:
        set_value(frames["income"], "NetIncomeLoss", "Q3 2026", NAN)
        set_value(frames["cash_flow"], "ShareBasedCompensation", "Q3 2026", float("inf"))
        summary = run(frames)
        dumped = summary.model_dump_json()
        assert "NaN" not in dumped and "Infinity" not in dumped
        payload = json.loads(dumped)
        assert payload["income"][3]["current"] is None
        assert FinancialSummary.model_validate_json(dumped) == summary


class TestSummarizeStatements:
    def test_round_trip_via_statement_tables(self, frames: dict[str, pd.DataFrame]) -> None:
        def table(key: str, statement: str, frequency: str) -> StatementTable:
            return StatementTable.from_dataframe(
                frames[key],
                statement=statement,  # type: ignore[arg-type]
                frequency=frequency,  # type: ignore[arg-type]
            )

        statements = FinancialStatements(
            income_quarterly=table("income", "income", "quarterly"),
            balance_sheet_quarterly=table("balance_sheet", "balance_sheet", "quarterly"),
            cash_flow_quarterly=table("cash_flow", "cash_flow", "quarterly"),
            income_annual=table("annual_income", "income", "annual"),
            balance_sheet_annual=table("annual_balance_sheet", "balance_sheet", "annual"),
            cash_flow_annual=table("annual_cash_flow", "cash_flow", "annual"),
        )
        # Serialize + reload, as the fetcher cache does.
        statements = FinancialStatements.model_validate_json(statements.model_dump_json())
        for basis in ("quarterly", "annual"):
            via_tables = summarize_statements(statements, period_basis=basis)  # type: ignore[arg-type]
            direct = run(frames, period_basis=basis)
            assert via_tables == direct, basis

    def test_none_tables_stay_none(self) -> None:
        statements = FinancialStatements(
            income_quarterly=StatementTable.from_dataframe(
                build_frame(INCOME_Q, Q_PERIODS), statement="income", frequency="quarterly"
            )
        )
        summary = summarize_statements(statements, current_period="Q2 2026")
        assert summary.current_period == "Q2 2026"
        assert metric(summary, "revenue").current == 11536 * M
        assert metric(summary, "operating_cash_flow").current is None
        assert summary.annual_period_table is None
        assert warning_codes(summary).count("missing_statement") == 2

    def test_summarize_delegates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, object] = {}

        def fake(*args: object, **kwargs: object) -> str:
            seen["args"], seen["kwargs"] = args, kwargs
            return "summary"

        monkeypatch.setattr(metrics, "compute_financial_summary", fake)
        result = summarize_statements(
            FinancialStatements(), period_basis="annual", current_period="FY 2025"
        )
        assert result == "summary"
        assert seen["args"] == (None, None, None)
        assert seen["kwargs"] == {
            "annual_income": None,
            "annual_balance_sheet": None,
            "annual_cash_flow": None,
            "period_basis": "annual",
            "current_period": "FY 2025",
        }
