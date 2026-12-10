"""Deterministic financial & earnings-quality engine (Workstream B).

Pure functions: statement DataFrames in, ``FinancialSummary`` out. No I/O, no network.

Input contract (*statement frame*, exactly what ``StatementTable.to_dataframe()`` and
edgartools ``Company.income_statement(..., as_dataframe=True)`` produce):

* index = XBRL concept name without prefix (duplicates possible: take the first non-null);
* a ``label`` column; optional metadata columns (``depth``, ``is_abstract``, ...) to ignore;
* period columns labelled ``"Q3 2026"`` / ``"FY 2025"`` (see ``models.period_columns``),
  newest first, float values with NaN for missing.

All numeric conventions (units, pct vs bps deltas, None for missing, never 0-fill) are
defined in ``models``. Every entry of ``models.METRIC_CATALOG`` must be emitted.

Resolution rules
----------------
* Each line item has an ordered list of candidate US-GAAP concepts; per period the first
  candidate with a non-null value wins, then a conservative full-match label regex. The
  concept used is recorded in ``MetricValue.note``.
* Derived values are exact arithmetic only (e.g. gross profit = revenue - cost of revenue
  when ``GrossProfit`` is absent; FCF = OCF - capex) and say so in the note. Sums of
  components require the primary component; absent optional components are listed in the
  note. Missing inputs give ``None`` plus one aggregated ``AnalysisWarning`` per line item.
* Balance-sheet quirk: edgartools quarterly balance sheets skip ``Q4 YYYY`` columns (the Q4
  instant is the fiscal year-end balance). A needed ``Q4 YYYY`` balance is read from the
  ``FY YYYY`` column of the annual balance sheet and the note says so.
* Q4 per-share quirk: companies never file a discrete Q4 EPS or Q4 weighted-average share
  count. edgartools fills Q4 EPS with ``Q4 net income / FY weighted shares`` (an un-rounded
  estimate that understates Q4 EPS for companies that buy back stock) and leaves Q4 shares
  empty. A synthesised Q4 EPS (not a whole-cent value, or equal to that estimate) is
  replaced: Q4 diluted shares = ``4 x FY - (Q1 + Q2 + Q3)`` (all three quarters required and
  the result within 5 % of Q3), Q4 EPS = ``Q4 net income / Q4 shares`` rounded to 4 decimals
  (net income available to common stockholders when reported, as in the EPS definition).
  If that is not possible, Q4 EPS is ``None`` with a note; a genuinely reported (whole-cent)
  Q4 EPS is kept as is.
* Composition: cash & short-term investments and total debt are sums of line items. When the
  current and a comparison period are not built from the same kinds of line items (e.g. cash
  only vs cash + short-term investments), that delta (and the net-cash delta) is ``None`` and
  an ``inconsistent_composition`` warning is recorded instead of comparing unlike totals.
* Stock splits: a diluted share count that jumps by a split-like ratio while EPS moves the
  opposite way is treated as a basis change, not dilution: EPS / share deltas are ``None``,
  the share-dilution flag is ``insufficient_data`` and a ``possible_stock_split`` warning is
  recorded.
* Trend tables are anchored to the analyzed period: they never show quarters or fiscal years
  that end after it (a ``period_table_truncated`` info note says when that shortens them).

Rounding: derived ``%``/``x`` values, derived Q4 EPS and all deltas are rounded to 4 decimals;
reported raw values (and exact USD/share-count sums/differences of them) are left unrounded.

Warning severity: ``info`` for benign notes (derived Q4 per-share values, truncated trend
tables); ``warning`` for data-quality gaps the analysis must acknowledge.

Quality-flag severity: ``triggered`` flags are ``warning``, or ``critical`` when the observed
value is beyond 2x the threshold distance from zero: more than twice an upper-bound threshold
(spread > 1,000 bps, dilution > 4 %, SBC > 30 % of revenue or > 100 % of FCF), or less than
half of the FCF-conversion minimum (< 35 %). ``clear``/``insufficient_data`` flags are ``info``.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, Protocol, TypeVar

import pandas as pd

from earnings_analyzer.models import (
    FLAG_DILUTION_YOY_PCT,
    FLAG_FCF_CONVERSION_MIN_PCT,
    FLAG_SBC_PCT_FCF,
    FLAG_SBC_PCT_REVENUE,
    FLAG_SPREAD_BPS_THRESHOLD,
    METRIC_CATALOG,
    METRIC_SPECS,
    PERIOD_LABEL_RE,
    AnalysisWarning,
    FinancialStatements,
    FinancialSummary,
    FlagCode,
    FlagStatus,
    MetricGroup,
    MetricSpec,
    MetricValue,
    PeriodBasis,
    PeriodTable,
    PeriodTableRow,
    QualityFlag,
    Severity,
    StatementKind,
    StatementTable,
    WarningSeverity,
    coerce_finite,
    is_period_label,
    period_columns,
    prior_quarter_label,
    year_ago_label,
)

logger = logging.getLogger(__name__)

#: Decimal places for derived %, bps, x and pct-change values.
ROUND_DIGITS = 4
#: A triggered flag is ``critical`` when the observed value is beyond this multiple of the
#: threshold (or below threshold / multiple for the FCF-conversion minimum).
CRITICAL_MULTIPLE = 2.0
#: Two reported amounts closer than this (USD) are treated as the same fact.
_SAME_AMOUNT_TOLERANCE = 0.5
#: Trend-table sizes: discrete quarters in ``raw_period_table``, fiscal years in
#: ``annual_period_table``.
TABLE_QUARTERS = 8
TABLE_YEARS = 3
#: A derived Q4 diluted share count (``4 x FY - (Q1 + Q2 + Q3)``) is only trusted within this
#: relative distance of the Q3 count (guards 53-week years, anti-dilution in loss quarters
#: and stock splits).
_Q4_SHARES_MAX_DRIFT = 0.05
#: ``EPS == net income / FY shares`` within this relative tolerance marks the edgartools
#: Q4 estimate.
_SYNTHESISED_EPS_RTOL = 1e-6
#: Stock-split signature (see ``_split_ratio``): the diluted share counts of two periods
#: differ by at least ``_SPLIT_MIN_RATIO`` (either direction) and sit close to a split factor:
#: within ``_SPLIT_HALF_TOLERANCE`` of 3-for-2 / 5-for-2, or ``_SPLIT_WHOLE_TOLERANCE`` of a
#: whole number >= 2. Without usable EPS evidence the ratio must be at least
#: ``_SPLIT_MIN_RATIO_NO_EPS`` and within ``_SPLIT_WHOLE_TOLERANCE_NO_EPS`` of a whole number
#: (a split moves the count by almost exactly its factor; a large issuance such as UROY's
#: 2.82x in a quarter that swung to a loss usually does not).
_SPLIT_MIN_RATIO = 1.4
_SPLIT_HALF_FACTORS = (1.5, 2.5)
_SPLIT_HALF_TOLERANCE = 0.04
_SPLIT_WHOLE_TOLERANCE = 0.08
_SPLIT_MIN_RATIO_NO_EPS = 2.75
_SPLIT_WHOLE_TOLERANCE_NO_EPS = 0.04

_T = TypeVar("_T")
FlagUnit = Literal["bps", "%"]
#: A note fragment and the period it applies to (``None``: the text names its own period).
_Remark = tuple[str, str | None]


class _Issue(NamedTuple):
    """An extra warning raised while resolving a value (e.g. a zero denominator)."""

    code: str
    message: str
    severity: WarningSeverity = "warning"


# ---------------------------------------------------------------------------
# Public numeric helpers
# ---------------------------------------------------------------------------


def _clean(value: object) -> float | None:
    """``value`` as a finite float, else ``None`` (NaN/inf/None/unparseable)."""
    try:
        return coerce_finite(value)
    except (TypeError, ValueError):
        return None


def _round(value: float | None, ndigits: int | None = ROUND_DIGITS) -> float | None:
    clean = _clean(value)
    if clean is None or ndigits is None:
        return clean
    rounded = round(clean, ndigits)
    return 0.0 if rounded == 0 else rounded  # normalise -0.0


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """``numerator / denominator`` or ``None`` when either is missing or the denominator is 0."""
    num, den = _clean(numerator), _clean(denominator)
    if num is None or den is None or den == 0:
        return None
    return _clean(num / den)


def pct_change(
    current: float | None, prior: float | None, *, ndigits: int | None = ROUND_DIGITS
) -> float | None:
    """Relative change in percent, ``(current - prior) / abs(prior) * 100``.

    ``None`` when either value is missing or ``prior == 0``. Rounded to ``ndigits``
    decimals (``None`` = unrounded).
    """
    cur, pri = _clean(current), _clean(prior)
    if cur is None or pri is None or pri == 0:
        return None
    return _round((cur - pri) / abs(pri) * 100.0, ndigits)


def bps_change(
    current_pct: float | None, prior_pct: float | None, *, ndigits: int | None = ROUND_DIGITS
) -> float | None:
    """Difference of two percentage-point values in basis points (``(cur - prior) * 100``)."""
    cur, pri = _clean(current_pct), _clean(prior_pct)
    if cur is None or pri is None:
        return None
    return _round((cur - pri) * 100.0, ndigits)


def abs_change(
    current: float | None, prior: float | None, *, ndigits: int | None = ROUND_DIGITS
) -> float | None:
    """Plain difference ``current - prior`` (``delta_unit == "abs"``); ``None`` if missing."""
    cur, pri = _clean(current), _clean(prior)
    if cur is None or pri is None:
        return None
    return _round(cur - pri, ndigits)


# ---------------------------------------------------------------------------
# Line-item specs
# ---------------------------------------------------------------------------


def _label_rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


def _normalize_label(label: str) -> str:
    text = label.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").strip().rstrip(":").strip()
    return re.sub(r"\s+", " ", text).lower()


@dataclass(frozen=True)
class _ItemSpec:
    """One reported line item: ordered candidate concepts + optional label fallback."""

    name: str
    concepts: tuple[str, ...]
    label_pattern: re.Pattern[str] | None = None
    #: Emit a ``missing_line_item`` warning when absent (composites handle their own).
    warn: bool = True


_REVENUE = _ItemSpec(
    "revenue",
    (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
        "RevenuesNetOfInterestExpense",
    ),
    _label_rx(r"(total )?(net )?(revenues?|sales)(,? net)?|(total )?net sales and revenues?"),
)
_COST_OF_REVENUE = _ItemSpec(
    "cost of revenue",
    ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    _label_rx(r"(total )?cost of (revenues?|sales|goods sold)"),
    warn=False,
)
_GROSS_PROFIT = _ItemSpec(
    "gross profit", ("GrossProfit",), _label_rx(r"gross (profit|margin)"), warn=False
)
_OPERATING_INCOME = _ItemSpec(
    "operating income",
    ("OperatingIncomeLoss",),
    _label_rx(r"(total )?operating income( \(loss\))?|income( \(loss\))? from operations"),
)
_NET_INCOME = _ItemSpec(
    "net income",
    ("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"),
    _label_rx(r"net (income|earnings)( \(loss\))?"),
)
_EPS_DILUTED = _ItemSpec(
    "diluted EPS",
    ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"),
    _label_rx(
        r"diluted (eps|earnings per share)|earnings per share,? diluted"
        r"|diluted net (income|earnings) per share"
    ),
)
#: Numerator of diluted EPS (after preferred dividends / participating securities); used to
#: derive Q4 EPS. Falls back to the headline net income when absent.
_EPS_NUMERATOR = _ItemSpec(
    "net income available to common stockholders",
    (
        "NetIncomeLossAvailableToCommonStockholdersDiluted",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ),
    warn=False,
)
_DILUTED_SHARES = _ItemSpec(
    "diluted weighted-average shares",
    (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    ),
    _label_rx(
        r"weighted[- ]average (number of )?(diluted shares( outstanding)?"
        r"|shares outstanding,? diluted|shares,? diluted)"
    ),
)
_OPERATING_CASH_FLOW = _ItemSpec(
    "operating cash flow",
    (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    _label_rx(
        r"net cash (provided by |generated by |from |used in |\(used in\) |"
        r"provided by \(used in\) )*operating activities"
    ),
)
_CAPEX = _ItemSpec(
    "capital expenditures",
    (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForCapitalImprovements",
    ),
    _label_rx(
        r"capital expenditures?|(purchases?|payments?|additions?|acquisitions?) "
        r"(of|for|to acquire) property,? (plant,? )?(and|&) equipment(, net)?"
    ),
)
_SBC = _ItemSpec(
    "stock-based compensation",
    ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
    _label_rx(r"(stock|share)[- ]based compensation( expense)?"),
)
_DIVIDENDS = _ItemSpec(
    "dividends",
    ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
    _label_rx(
        r"(cash )?dividends paid( to (common )?(stockholders|shareholders))?"
        r"|payments? (of|for) (cash )?dividends"
    ),
    warn=False,
)
_BUYBACKS = _ItemSpec(
    "share repurchases",
    ("PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"),
    _label_rx(
        r"(repurchases?|purchases?) of (common )?(stock|shares)"
        r"|payments? for repurchases? of common stock"
    ),
    warn=False,
)
_CASH_AND_STI = _ItemSpec(
    "cash, cash equivalents and short-term investments",
    ("CashCashEquivalentsAndShortTermInvestments",),
    _label_rx(r"(total )?cash,? cash equivalents,? and short-term investments"),
    warn=False,
)
_CASH = _ItemSpec(
    "cash and cash equivalents",
    ("CashAndCashEquivalentsAtCarryingValue", "Cash"),
    _label_rx(r"cash and cash equivalents(, at carrying value)?"),
    warn=False,
)
_SHORT_TERM_INVESTMENTS = _ItemSpec(
    "short-term investments",
    (
        "ShortTermInvestments",
        "MarketableSecuritiesCurrent",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
        "DebtSecuritiesCurrent",  # e.g. NVIDIA "Marketable debt securities"
        "AvailableForSaleSecuritiesCurrent",
        "HeldToMaturitySecuritiesCurrent",
        "OtherShortTermInvestments",
        # EquitySecuritiesFvNi is deliberately absent: not a short-term debt investment.
    ),
    warn=False,
)
#: Long-term debt INCLUDING current maturities.
_LT_DEBT_TOTAL = _ItemSpec(
    "long-term debt",
    ("LongTermDebt", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"),
    warn=False,
)
_LT_DEBT_NONCURRENT = _ItemSpec(
    "long-term debt",
    ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"),
    warn=False,
)
_LT_DEBT_CURRENT = _ItemSpec(
    "current maturities of long-term debt",
    ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
    warn=False,
)
_SHORT_TERM_BORROWINGS = _ItemSpec(
    "short-term borrowings",
    (
        "ShortTermBorrowings",
        "NotesAndLoansPayableCurrent",
        "LoansPayableCurrent",
        "CommercialPaper",
        "OtherShortTermBorrowings",
        # Coca-Cola tags its current "Loans and notes payable" with the (current + noncurrent)
        # element; last resort only, and the note says how it was read.
        "NotesAndLoansPayable",
    ),
    warn=False,
)
#: Total current debt (current maturities + short-term borrowings).
_DEBT_CURRENT = _ItemSpec("current debt", ("DebtCurrent",), warn=False)
_CURRENT_ASSETS = _ItemSpec(
    "current assets", ("AssetsCurrent",), _label_rx(r"total current assets|assets,? current")
)
_CURRENT_LIABILITIES = _ItemSpec(
    "current liabilities",
    ("LiabilitiesCurrent",),
    _label_rx(r"total current liabilities|liabilities,? current"),
)
_ACCOUNTS_RECEIVABLE = _ItemSpec(
    "accounts receivable",
    (
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent",
    ),
    _label_rx(r"accounts receivable(,? net)?|(trade )?(accounts )?receivables?,? net"),
)
_INVENTORY = _ItemSpec("inventory", ("InventoryNet",), _label_rx(r"inventor(y|ies)(,? net)?"))

_CONCEPT_REMARKS: dict[str, str] = {
    "ProfitLoss": "ProfitLoss includes income attributable to noncontrolling interests",
    "NetIncomeLossAvailableToCommonStockholdersBasic": (
        "NetIncomeLossAvailableToCommonStockholdersBasic is after preferred dividends"
    ),
    "PaymentsToAcquireProductiveAssets": (
        "PaymentsToAcquireProductiveAssets may include intangible/other productive assets"
    ),
    "NotesAndLoansPayable": (
        "NotesAndLoansPayable read as short-term loans and notes payable (current liabilities)"
    ),
    "OtherShortTermInvestments": (
        "OtherShortTermInvestments may cover only part of the short-term investments"
    ),
    **{
        concept: f"{concept} includes finance lease obligations"
        for concept in (
            "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
            "LongTermDebtAndCapitalLeaseObligations",
            "LongTermDebtAndCapitalLeaseObligationsCurrent",
        )
    },
}

_NO_BORROWINGS = "short-term borrowings / commercial paper not in the statement data (not added)"

#: Line items each statement kind is searched for (``_SBC`` falls back to the income
#: statement). This is the single source of ``CONCEPT_CANDIDATES``.
_STATEMENT_ITEM_SPECS: dict[StatementKind, tuple[_ItemSpec, ...]] = {
    "income": (
        _REVENUE,
        _COST_OF_REVENUE,
        _GROSS_PROFIT,
        _OPERATING_INCOME,
        _NET_INCOME,
        _EPS_DILUTED,
        _EPS_NUMERATOR,
        _DILUTED_SHARES,
        _SBC,
    ),
    "balance_sheet": (
        _CASH_AND_STI,
        _CASH,
        _SHORT_TERM_INVESTMENTS,
        _LT_DEBT_TOTAL,
        _LT_DEBT_NONCURRENT,
        _LT_DEBT_CURRENT,
        _SHORT_TERM_BORROWINGS,
        _DEBT_CURRENT,
        _CURRENT_ASSETS,
        _CURRENT_LIABILITIES,
        _ACCOUNTS_RECEIVABLE,
        _INVENTORY,
    ),
    "cash_flow": (
        _OPERATING_CASH_FLOW,
        _CAPEX,
        _SBC,
        _DIVIDENDS,
        _BUYBACKS,
    ),
}

#: Every US-GAAP concept (no ``us-gaap:`` prefix) that ``metrics`` can resolve for a catalog
#: metric, per statement kind, in resolution-priority order and de-duplicated. The fetcher
#: uses it to back-fill rows that edgartools' standardized statement frames drop.
CONCEPT_CANDIDATES: dict[str, tuple[str, ...]] = {
    kind: tuple(dict.fromkeys(concept for spec in specs for concept in spec.concepts))
    for kind, specs in _STATEMENT_ITEM_SPECS.items()
}

#: Composition labels of the summed balance-sheet metrics (see ``_Resolved.parts``).
_PART_CASH = "cash and cash equivalents"
_PART_STI = "short-term investments"
_PART_LT_DEBT = "long-term debt"
_PART_CURRENT_DEBT = "current debt (current maturities or short-term borrowings)"


# ---------------------------------------------------------------------------
# Resolution results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Resolved:
    """One value for one period with its provenance and the reason when it is missing."""

    value: float | None = None
    source: str | None = None
    reason: str | None = None
    remarks: tuple[_Remark, ...] = ()
    #: ``(line item, statement)`` pairs absent in a period the statement does cover.
    missing: tuple[tuple[str, str], ...] = ()
    #: Extra warnings (e.g. zero denominators, derived Q4 per-share values).
    issues: tuple[_Issue, ...] = ()
    #: Kinds of line items a summed value is built from (``_PART_*``); compared across
    #: periods before computing a delta.
    parts: tuple[str, ...] = ()

    def with_remark(self, text: str, period: str | None = None) -> _Resolved:
        return replace(self, remarks=_unique([*self.remarks, (text, period)]))


def _unique(items: Iterable[_T]) -> tuple[_T, ...]:
    return tuple(dict.fromkeys(items))


def _upper_first(text: str) -> str:
    """``"diluted EPS" -> "Diluted EPS"`` (unlike ``str.capitalize`` it keeps the rest)."""
    return text[:1].upper() + text[1:]


def _derived(
    value: float | None,
    inputs: Sequence[_Resolved],
    *,
    source: str | None = None,
    reason: str | None = None,
    remarks: Sequence[_Remark] = (),
    issues: Sequence[_Issue] = (),
) -> _Resolved:
    """Combine ``inputs`` provenance into a derived result (exact arithmetic only)."""
    value = _clean(value)
    if value is None:
        absent = [i.reason or "input not available" for i in inputs if i.value is None]
        if absent:
            reason = "; ".join(_unique(absent))
    return _Resolved(
        value=value,
        source=source if value is not None else None,
        reason=None if value is not None else (reason or "not available"),
        remarks=_unique([r for i in inputs for r in i.remarks] + list(remarks)),
        missing=_unique(m for i in inputs for m in i.missing),
        issues=_unique([x for i in inputs for x in i.issues] + list(issues)),
    )


# ---------------------------------------------------------------------------
# Statement access
# ---------------------------------------------------------------------------


def _truthy(value: object) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


class _Source(Protocol):
    def has(self, period: str) -> bool: ...

    def where(self, period: str) -> str: ...

    def find(self, spec: _ItemSpec, period: str) -> _Resolved: ...


class _Statement:
    """Lookup over one statement frame: concept -> period -> first non-null value."""

    def __init__(self, df: pd.DataFrame | None, name: str) -> None:
        self.name = name
        self.periods: list[str] = []
        self._values: dict[str, dict[str, float]] = {}
        self._labels: dict[str, str] = {}
        self._rows: list[tuple[str, str]] = []  # non-abstract (concept, label), frame order
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return
        frame = df
        if "concept" in frame.columns and frame.index.name != "concept":
            frame = frame.set_index("concept")
        frame = frame.loc[:, ~frame.columns.duplicated()]
        self.periods = period_columns(frame)
        n_rows = len(frame)
        labels = frame["label"].tolist() if "label" in frame.columns else [None] * n_rows
        abstract = (
            frame["is_abstract"].tolist() if "is_abstract" in frame.columns else [False] * n_rows
        )
        columns = {p: frame[p].tolist() for p in self.periods}
        for i, raw_concept in enumerate(frame.index):
            concept = str(raw_concept)
            raw_label = labels[i]
            label = raw_label.strip() if isinstance(raw_label, str) and raw_label.strip() else None
            self._labels.setdefault(concept, label or concept)
            if not (_truthy(abstract[i]) or concept.endswith("Abstract")):
                self._rows.append((concept, label or concept))
            slot = self._values.setdefault(concept, {})
            for period in self.periods:
                if period not in slot:
                    value = _clean(columns[period][i])
                    if value is not None:
                        slot[period] = value

    @property
    def provided(self) -> bool:
        return bool(self.periods)

    def has(self, period: str) -> bool:
        return period in self.periods

    def where(self, period: str) -> str:
        return self.name

    def value(self, concept: str, period: str) -> float | None:
        return self._values.get(concept, {}).get(period)

    def find(self, spec: _ItemSpec, period: str) -> _Resolved:
        if not self.has(period):
            reason = (
                f"{self.name} not provided"
                if not self.provided
                else f"{period} not in the {self.name}"
            )
            return _Resolved(reason=reason)
        for concept in spec.concepts:
            value = self.value(concept, period)
            if value is not None:
                remark = _CONCEPT_REMARKS.get(concept)
                remarks = ((remark, period),) if remark else ()
                return _Resolved(value=value, source=concept, remarks=remarks)
        if spec.label_pattern is not None:
            for concept, label in self._rows:
                if concept in spec.concepts:
                    continue
                if spec.label_pattern.fullmatch(_normalize_label(label)):
                    value = self.value(concept, period)
                    if value is not None:
                        return _Resolved(
                            value=value,
                            source=f"{concept} (label match '{label}')",
                            remarks=((f"{spec.name} resolved by label fallback", period),),
                        )
        missing = ((spec.name, self.name),) if spec.warn else ()
        return _Resolved(reason=f"{spec.name} not reported", missing=missing)


class _Q4BalanceFallback:
    """Quarterly balance sheet that reads a missing ``Q4 YYYY`` from annual ``FY YYYY``."""

    def __init__(self, quarterly: _Statement, annual: _Statement) -> None:
        self.quarterly = quarterly
        self.annual = annual
        self.name = quarterly.name

    @property
    def provided(self) -> bool:
        return self.quarterly.provided

    @staticmethod
    def _fy_for(period: str) -> str | None:
        return f"FY {period[3:]}" if period.startswith("Q4 ") else None

    def _uses_annual(self, period: str) -> bool:
        fy = self._fy_for(period)
        return not self.quarterly.has(period) and fy is not None and self.annual.has(fy)

    def has(self, period: str) -> bool:
        return self.quarterly.has(period) or self._uses_annual(period)

    def where(self, period: str) -> str:
        if self._uses_annual(period):
            return f"{self.annual.name} ({self._fy_for(period)} column used for {period})"
        return self.quarterly.name

    def find(self, spec: _ItemSpec, period: str) -> _Resolved:
        if not self._uses_annual(period):
            return self.quarterly.find(spec, period)
        fy = self._fy_for(period)
        assert fy is not None
        resolved = self.annual.find(spec, fy)
        where = self.where(period)
        resolved = replace(
            resolved,
            missing=tuple((name, where) for name, _ in resolved.missing),
            remarks=tuple((text, period if p == fy else p) for text, p in resolved.remarks),
        )
        return resolved.with_remark(
            f"{period} balance taken from the {fy} column of the {self.annual.name} "
            f"(same fiscal year-end instant; the {self.quarterly.name} has no {period} column)"
        )


class _Chain:
    """Try several statements in order (e.g. SBC: cash flow, then income statement).

    A ``missing_line_item`` is only recorded when the primary (first) statement covers the
    period; a primary statement lacking the period is already a ``period_not_found``.
    """

    def __init__(self, *sources: _Source) -> None:
        self.sources = sources

    def has(self, period: str) -> bool:
        return any(s.has(period) for s in self.sources)

    def where(self, period: str) -> str:
        return " or ".join(s.where(period) for s in self.sources if s.has(period))

    def find(self, spec: _ItemSpec, period: str) -> _Resolved:
        results = [s.find(spec, period) for s in self.sources]
        for result in results:
            if result.value is not None:
                return result
        if not self.sources[0].has(period):
            return results[0]
        missing = ((spec.name, self.where(period)),) if spec.warn else ()
        return _Resolved(reason=f"{spec.name} not reported", missing=missing)


# ---------------------------------------------------------------------------
# Per-period computation
# ---------------------------------------------------------------------------


def _magnitude(resolved: _Resolved, what: str, period: str) -> _Resolved:
    """Outflows are stored as positive magnitudes; a negative sign is flipped and noted."""
    if resolved.value is not None and resolved.value < 0:
        return replace(resolved, value=abs(resolved.value)).with_remark(
            f"{what} reported with a negative sign; magnitude used (stored as a positive outflow)",
            period,
        )
    return resolved


def _same_amount(a: float, b: float) -> bool:
    return a != 0 and abs(a - b) <= _SAME_AMOUNT_TOLERANCE


def _ratio(
    numerator: _Resolved,
    denominator: _Resolved,
    *,
    denominator_name: str,
    period: str,
    scale: float = 100.0,
    warn_non_positive: bool = False,
) -> _Resolved:
    """``numerator / denominator * scale``, only when the denominator is positive."""
    inputs = (numerator, denominator)
    if numerator.value is None or denominator.value is None:
        return _derived(None, inputs)
    if denominator.value <= 0:
        reason = f"not meaningful: {denominator_name} <= 0"
        issues: tuple[_Issue, ...] = ()
        if warn_non_positive:
            issues = (
                _Issue(
                    "not_meaningful",
                    f"{_upper_first(denominator_name)} is {_fmt_num(denominator.value)} for "
                    f"{period}; ratios that divide by it are n/a (they are not computed for a "
                    "zero or negative denominator).",
                ),
            )
        return _derived(None, inputs, reason=reason, issues=issues)
    ratio = safe_div(numerator.value, denominator.value)
    return _derived(None if ratio is None else ratio * scale, inputs)


class _Engine:
    """Computes every line item and catalog metric for one period of a set of frames."""

    def __init__(
        self,
        income: _Source,
        balance: _Source,
        cash_flow: _Source,
        *,
        annual_income: _Statement | None = None,
    ) -> None:
        self.income = income
        self.balance = balance
        self.cash_flow = cash_flow
        #: Quarterly engines only: the annual income statement used to derive Q4 per-share
        #: values (``FY`` weighted shares).
        self.annual_income = annual_income
        self._cache: dict[str, dict[str, _Resolved]] = {}

    def items(self, period: str | None) -> dict[str, _Resolved]:
        if period is None:
            return {}
        if period not in self._cache:
            self._cache[period] = self._compute(period)
        return self._cache[period]

    # -- composites ---------------------------------------------------------

    def _gross_profit(self, period: str, revenue: _Resolved) -> _Resolved:
        reported = self.income.find(_GROSS_PROFIT, period)
        if reported.value is not None or not self.income.has(period):
            return reported
        cost = self.income.find(_COST_OF_REVENUE, period)
        if revenue.value is not None and cost.value is not None:
            return _derived(
                revenue.value - cost.value,
                (revenue, cost),
                source=f"derived: {revenue.source} - {cost.source}",
                remarks=(
                    ("GrossProfit not reported; derived as revenue - cost of revenue", period),
                ),
            )
        why = "cost of revenue" if revenue.value is not None else "revenue"
        return _Resolved(
            reason=f"gross profit not reported and not derivable ({why} not reported)",
            missing=(("gross profit", self.income.where(period)),),
        )

    def _cash_and_sti(self, period: str) -> _Resolved:
        bs = self.balance
        combined = bs.find(_CASH_AND_STI, period)
        if combined.value is not None:
            return replace(combined, parts=(_PART_CASH, _PART_STI))
        if not bs.has(period):
            return combined
        cash = bs.find(_CASH, period)
        if cash.value is None:
            return _Resolved(
                reason="cash and cash equivalents not reported",
                missing=(("cash and cash equivalents", bs.where(period)),),
                remarks=cash.remarks,
            )
        sti = bs.find(_SHORT_TERM_INVESTMENTS, period)
        if sti.value is None:
            resolved = _derived(
                cash.value,
                (cash,),
                source=cash.source,
                remarks=(
                    (
                        "short-term investments / marketable securities not in the statement "
                        "data; cash and cash equivalents only",
                        period,
                    ),
                ),
            )
            return replace(resolved, parts=(_PART_CASH,))
        resolved = _derived(
            cash.value + sti.value, (cash, sti), source=f"{cash.source} + {sti.source}"
        )
        return replace(resolved, parts=(_PART_CASH, _PART_STI))

    def _total_debt(self, period: str) -> _Resolved:
        bs = self.balance
        total = bs.find(_LT_DEBT_TOTAL, period)
        if not bs.has(period):
            return total
        borrowings = bs.find(_SHORT_TERM_BORROWINGS, period)
        current_ltd = bs.find(_LT_DEBT_CURRENT, period)
        remarks: list[_Remark] = []

        def borrowings_duplicate() -> bool:
            if borrowings.value is None or current_ltd.value is None:
                return False
            if _same_amount(borrowings.value, current_ltd.value):
                remarks.append(
                    (
                        f"{borrowings.source} equals {current_ltd.source} "
                        f"({_fmt_usd(borrowings.value)}); treated as the same current debt "
                        "and counted once",
                        period,
                    )
                )
                return True
            return False

        both = (_PART_LT_DEBT, _PART_CURRENT_DEBT)
        if total.value is not None:
            parts = [total]
            remarks.append((f"{total.source} already includes current maturities", None))
            if borrowings.value is None:
                remarks.append((_NO_BORROWINGS, period))
            elif not borrowings_duplicate():
                parts.append(borrowings)
            return self._sum(parts, remarks, both)

        noncurrent = bs.find(_LT_DEBT_NONCURRENT, period)
        if noncurrent.value is None:
            return _Resolved(
                reason="no long-term debt line item reported (total debt is not assumed to be 0)",
                missing=(("long-term debt", bs.where(period)),),
                remarks=noncurrent.remarks,
            )
        parts = [noncurrent]
        debt_current = bs.find(_DEBT_CURRENT, period)
        if debt_current.value is not None:
            # DebtCurrent already contains short-term borrowings: never add those on top.
            parts.append(debt_current)
            remarks.append(
                (
                    "DebtCurrent used for current debt (current maturities + short-term "
                    "borrowings)",
                    None,
                )
            )
            return self._sum(parts, remarks, both)
        if current_ltd.value is not None:
            parts.append(current_ltd)
        else:
            remarks.append(
                (
                    "current maturities of long-term debt not in the statement data (not added)",
                    period,
                )
            )
        if borrowings.value is None:
            remarks.append((_NO_BORROWINGS, period))
        elif not borrowings_duplicate():
            parts.append(borrowings)
        return self._sum(parts, remarks, both if len(parts) > 1 else (_PART_LT_DEBT,))

    @staticmethod
    def _sum(
        parts: Sequence[_Resolved], remarks: Sequence[_Remark], kinds: tuple[str, ...]
    ) -> _Resolved:
        values = [p.value for p in parts if p.value is not None]
        resolved = _derived(
            math.fsum(values),
            parts,
            source=" + ".join(str(p.source) for p in parts),
            remarks=remarks,
        )
        return replace(resolved, parts=kinds)

    # -- Q4 per-share values ------------------------------------------------

    def _derive_q4_shares(self, year: str) -> tuple[_Resolved | None, str]:
        """``4 x FY - (Q1 + Q2 + Q3)`` diluted weighted-average shares, or the reason why not."""
        fy = f"FY {year}"
        annual = self.annual_income
        fy_shares = annual.find(_DILUTED_SHARES, fy).value if annual is not None else None
        if fy_shares is None:
            return None, f"the {fy} diluted share count is not available"
        quarters = [f"Q{n} {year}" for n in (1, 2, 3)]
        values = [self.income.find(_DILUTED_SHARES, q).value for q in quarters]
        absent = [q for q, v in zip(quarters, values, strict=True) if v is None]
        if absent:
            plural = "counts are" if len(absent) > 1 else "count is"
            return None, f"the {', '.join(absent)} diluted share {plural} not available"
        q1, q2, q3 = (v for v in values if v is not None)
        derived = math.fsum([4.0 * fy_shares, -q1, -q2, -q3])
        if derived <= 0 or q3 <= 0 or abs(derived / q3 - 1.0) > _Q4_SHARES_MAX_DRIFT:
            return None, (
                f"4 x {fy} minus Q1-Q3 gives {_fmt_shares(derived)}, more than "
                f"{_fmt_num(_Q4_SHARES_MAX_DRIFT * 100)}% away from the Q3 {year} count of "
                f"{_fmt_shares(q3)}"
            )
        return (
            _Resolved(
                value=derived,
                source=f"derived: 4 x {fy} - (Q1 + Q2 + Q3 {year}) diluted weighted-average shares",
                remarks=(
                    (
                        f"Q4 {year} diluted weighted-average shares are not reported in XBRL; "
                        f"derived as 4 x the {fy} weighted average minus the Q1-Q3 {year} "
                        "weighted averages (an approximation that assumes equal-length quarters)",
                        None,
                    ),
                ),
            ),
            "",
        )

    def _is_synthesised_q4_eps(
        self, eps: float, numerators: Sequence[_Resolved], year: str
    ) -> bool:
        """True for the edgartools Q4 estimate: not a whole-cent value, or exactly
        ``Q4 net income / FY diluted shares`` (for either EPS numerator)."""
        cents = eps * 100.0
        if abs(cents - round(cents)) > 1e-6:
            return True
        annual = self.annual_income
        fy_shares = annual.find(_DILUTED_SHARES, f"FY {year}").value if annual else None
        for numerator in numerators:
            estimate = safe_div(numerator.value, fy_shares)
            if estimate is not None and math.isclose(eps, estimate, rel_tol=_SYNTHESISED_EPS_RTOL):
                return True
        return False

    def _q4_per_share(
        self, period: str, net_income: _Resolved, eps: _Resolved, shares: _Resolved
    ) -> tuple[_Resolved, _Resolved]:
        """Replace edgartools' synthesised Q4 EPS and fill the missing Q4 share count."""
        if self.annual_income is None or not period.startswith("Q4 "):
            return eps, shares
        if not self.income.has(period):
            return eps, shares
        year = period[3:]
        derived, why_not = self._derive_q4_shares(year)
        shares_derived = shares.value is None and derived is not None
        if shares_derived:
            assert derived is not None
            shares = derived
        elif shares.value is None:
            shares = replace(shares, reason=f"{shares.reason}; not derivable ({why_not})")

        # Diluted EPS divides income available to common stockholders (after preferred
        # dividends); the headline net income is the fallback.
        common = self.income.find(_EPS_NUMERATOR, period)
        numerator = common if common.value is not None else net_income
        synthesised = eps.value is not None and self._is_synthesised_q4_eps(
            eps.value, (common, net_income), year
        )
        if eps.value is not None and not synthesised:
            if shares_derived:
                issue = _Issue(
                    "q4_per_share_derived",
                    f"{period} diluted weighted-average shares are not reported in XBRL; "
                    f"{_fmt_shares(shares.value or 0.0)} was derived as 4 x the FY {year} "
                    f"weighted average minus the Q1-Q3 {year} weighted averages.",
                    "info",
                )
                shares = replace(shares, issues=(issue,))
            return eps, shares

        why: str | None = None
        if numerator.value is None:
            why = f"{period} net income is not reported"
        elif shares.value is None:
            why = why_not or f"the {period} diluted share count is not available"
        elif shares.value <= 0:
            why = f"the {period} diluted share count is not positive"
        if why is not None:
            if not synthesised:  # never reported: the missing-line-item warning covers it
                return replace(eps, reason=f"{eps.reason}; not derivable ({why})"), shares
            message = (
                f"{period} diluted EPS is not reported in XBRL and could not be derived "
                f"({why}); it is shown as n/a rather than the edgartools full-year-share "
                "estimate."
            )
            return (
                _Resolved(
                    reason=f"Q4 diluted EPS not reported in XBRL; not derivable ({why})",
                    issues=(_Issue("q4_eps_not_derivable", message),),
                ),
                shares,
            )

        assert numerator.value is not None and shares.value is not None
        value = _round(numerator.value / shares.value)
        assert value is not None
        numerator_name = "net income" if numerator is net_income else _EPS_NUMERATOR.name
        shares_text = (
            f"{_fmt_shares(shares.value)} shares derived as 4 x the FY {year} weighted average "
            f"minus the Q1-Q3 {year} weighted averages"
            if shares_derived
            else f"{_fmt_shares(shares.value)} reported shares"
        )
        issue = _Issue(
            "q4_per_share_derived",
            f"{period} diluted EPS is not reported in XBRL; {_fmt_num(value)} was derived as "
            f"{period} {numerator_name} / {shares_text}. The 8-K earnings release figure is "
            "authoritative.",
            "info",
        )
        eps = _Resolved(
            value=value,
            source=f"derived: {numerator.source} / {period} diluted weighted-average shares",
            remarks=(
                *numerator.remarks,
                (
                    f"{period} diluted EPS is not reported in XBRL; derived as {period} "
                    f"{numerator_name} / diluted weighted-average shares, rounded to 4 decimals "
                    "(an approximation: the 8-K earnings release figure is authoritative)",
                    None,
                ),
            ),
            issues=(issue,),
        )
        if shares_derived:
            shares = replace(shares, issues=(issue,))
        return eps, shares

    # -- everything for one period ------------------------------------------

    def _compute(self, period: str) -> dict[str, _Resolved]:
        inc, bs, cf = self.income, self.balance, self.cash_flow
        revenue = inc.find(_REVENUE, period)
        gross_profit = self._gross_profit(period, revenue)
        operating_income = inc.find(_OPERATING_INCOME, period)
        net_income = inc.find(_NET_INCOME, period)
        eps, shares = self._q4_per_share(
            period,
            net_income,
            inc.find(_EPS_DILUTED, period),
            inc.find(_DILUTED_SHARES, period),
        )

        ocf = cf.find(_OPERATING_CASH_FLOW, period)
        capex = _magnitude(cf.find(_CAPEX, period), "capex", period)
        if ocf.value is not None and capex.value is not None:
            fcf = _derived(ocf.value - capex.value, (ocf, capex))
        else:
            fcf = _derived(None, (ocf, capex))
        sbc = _Chain(cf, inc).find(_SBC, period)
        dividends = _magnitude(cf.find(_DIVIDENDS, period), "dividends", period)
        buybacks = _magnitude(cf.find(_BUYBACKS, period), "share repurchases", period)

        cash_sti = self._cash_and_sti(period)
        total_debt = self._total_debt(period)
        if cash_sti.value is not None and total_debt.value is not None:
            net_cash = replace(
                _derived(cash_sti.value - total_debt.value, (cash_sti, total_debt)),
                parts=(*cash_sti.parts, *total_debt.parts),
            )
        else:
            net_cash = _derived(None, (cash_sti, total_debt))
        current_assets = bs.find(_CURRENT_ASSETS, period)
        current_liabilities = bs.find(_CURRENT_LIABILITIES, period)

        def over_revenue(numerator: _Resolved) -> _Resolved:
            return _ratio(
                numerator,
                revenue,
                denominator_name="revenue",
                period=period,
                warn_non_positive=True,
            )

        return {
            "revenue": revenue,
            "gross_profit": gross_profit,
            "operating_income": operating_income,
            "net_income": net_income,
            "eps_diluted": eps,
            "gross_margin": over_revenue(gross_profit),
            "operating_margin": over_revenue(operating_income),
            "net_margin": over_revenue(net_income),
            "operating_cash_flow": ocf,
            "capex": capex,
            "free_cash_flow": fcf,
            "fcf_margin": over_revenue(fcf),
            "fcf_conversion": _ratio(fcf, net_income, denominator_name="net income", period=period),
            "sbc": sbc,
            "sbc_pct_revenue": over_revenue(sbc),
            "sbc_pct_fcf": _ratio(sbc, fcf, denominator_name="free cash flow", period=period),
            "diluted_shares": shares,
            "dividends": dividends,
            "buybacks": buybacks,
            "cash_and_st_investments": cash_sti,
            "total_debt": total_debt,
            "net_cash": net_cash,
            "current_ratio": _ratio(
                current_assets,
                current_liabilities,
                denominator_name="current liabilities",
                period=period,
                scale=1.0,
                warn_non_positive=True,
            ),
            "accounts_receivable": bs.find(_ACCOUNTS_RECEIVABLE, period),
            "inventory": bs.find(_INVENTORY, period),
        }


# ---------------------------------------------------------------------------
# Metric assembly
# ---------------------------------------------------------------------------

_FORMULAS: dict[str, str] = {
    "gross_margin": "Gross profit / revenue x 100.",
    "operating_margin": "Operating income / revenue x 100.",
    "net_margin": "Net income / revenue x 100.",
    "capex": "Stored as a positive cash-outflow magnitude.",
    "free_cash_flow": "Operating cash flow - capex.",
    "fcf_margin": "Free cash flow / revenue x 100.",
    "fcf_conversion": "Free cash flow / net income x 100 (only when net income > 0).",
    "sbc_pct_revenue": "Stock-based compensation / revenue x 100.",
    "sbc_pct_fcf": "Stock-based compensation / free cash flow x 100 (only when FCF > 0).",
    "dividends": "Cash dividends paid (positive magnitude); informational.",
    "buybacks": "Cash paid for share repurchases (positive magnitude); informational.",
    "total_debt": "Debt only; excludes operating lease liabilities.",
    "net_cash": (
        "Cash & short-term investments - total debt (negative = net debt); "
        "excludes operating lease liabilities."
    ),
    "current_ratio": "Current assets / current liabilities.",
}

_DERIVED_UNITS = frozenset({"%", "x"})


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith(".") else f"{text}."


def _compose_note(
    formula: str | None,
    slots: Sequence[tuple[str, _Resolved]],
    delta_remarks: Sequence[str],
) -> str | None:
    parts: list[str] = [formula] if formula else []
    sources = [(period, r.source) for period, r in slots if r.value is not None and r.source]
    distinct = _unique(source for _, source in sources)
    if len(distinct) == 1:
        parts.append(f"Source: {distinct[0]}.")
    elif distinct:
        parts.append("Sources: " + "; ".join(f"{p} {s}" for p, s in sources) + ".")
    remark_periods: dict[str, list[str]] = {}
    for _, resolved in slots:
        for text, period in resolved.remarks:
            periods = remark_periods.setdefault(text, [])
            if period is not None and period not in periods:
                periods.append(period)
    for text, periods in remark_periods.items():
        parts.append(_sentence(f"{text} ({', '.join(periods)})" if periods else text))
    reasons: dict[str, list[str]] = {}
    for period, resolved in slots:
        if resolved.value is None:
            reasons.setdefault(resolved.reason or "not available", []).append(period)
    parts.extend(f"n/a for {', '.join(periods)}: {why}." for why, periods in reasons.items())
    parts.extend(delta_remarks)
    note = " ".join(p for p in parts if p)
    return note or None


def _delta(spec: MetricSpec, current: float | None, prior: float | None) -> float | None:
    if spec.delta_unit == "pct":
        return pct_change(current, prior)
    if spec.delta_unit == "bps":
        return bps_change(current, prior)
    return abs_change(current, prior)


def _build_metric(
    spec: MetricSpec,
    current_period: str | None,
    prior_qoq_period: str | None,
    prior_yoy_period: str | None,
    current: _Resolved,
    prior_qoq: _Resolved,
    prior_yoy: _Resolved,
    *,
    suppressed: Mapping[str, str] | None = None,
) -> MetricValue:
    """One catalog metric; ``suppressed`` maps ``"QoQ"``/``"YoY"`` to the reason that delta is
    not computed (unlike compositions, possible stock split)."""
    suppressed = suppressed or {}
    qoq_delta = _delta(spec, current.value, prior_qoq.value)
    yoy_delta = _delta(spec, current.value, prior_yoy.value)
    delta_remarks: list[str] = []
    if "QoQ" in suppressed:
        qoq_delta = None
    if "YoY" in suppressed:
        yoy_delta = None
    for label, delta, prior, period in (
        ("QoQ", qoq_delta, prior_qoq.value, prior_qoq_period),
        ("YoY", yoy_delta, prior_yoy.value, prior_yoy_period),
    ):
        if label in suppressed:
            delta_remarks.append(_sentence(f"{label} change not computed: {suppressed[label]}"))
        elif delta is None and current.value is not None and prior == 0:
            delta_remarks.append(f"{label} change undefined ({period} value is 0).")
    slots = [
        (period, resolved)
        for period, resolved in (
            (current_period, current),
            (prior_qoq_period, prior_qoq),
            (prior_yoy_period, prior_yoy),
        )
        if period is not None
    ]

    def stored(value: float | None) -> float | None:
        return _round(value) if spec.unit in _DERIVED_UNITS else value

    return MetricValue(
        key=spec.key,
        name=spec.name,
        current=stored(current.value),
        prior_qoq=stored(prior_qoq.value),
        prior_yoy=stored(prior_yoy.value),
        qoq_delta=qoq_delta,
        yoy_delta=yoy_delta,
        unit=spec.unit,
        delta_unit=spec.delta_unit,
        note=_compose_note(_FORMULAS.get(spec.key), slots, delta_remarks),
    )


# ---------------------------------------------------------------------------
# Quality flags
# ---------------------------------------------------------------------------


def _fmt_num(value: float, *, signed: bool = False) -> str:
    text = f"{value:+,.4f}" if signed else f"{value:,.4f}"
    text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", "+0"} else text


def _fmt_usd(value: float) -> str:
    body = f"{abs(value):,.0f}" if float(value).is_integer() else f"{abs(value):,.2f}"
    return f"-${body}" if value < 0 else f"${body}"


def _fmt_shares(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def _fmt_eps(value: float) -> str:
    """Per-share amount: ``2.97 -> "$2.97"``, ``-0.2 -> "-$0.2"``, ``0.9174 -> "$0.9174"``."""
    return f"-${_fmt_num(-value)}" if value < 0 else f"${_fmt_num(value)}"


def _fmt_ratio(ratio: float) -> str:
    """Share-count ratio as ``"14.58x"`` (forward) or ``"1/10.00x"`` (reverse)."""
    return f"{ratio:,.2f}x" if ratio >= 1 else f"1/{1 / ratio:,.2f}x"


def _severity(triggered: bool, critical: bool) -> tuple[FlagStatus, Severity]:
    if not triggered:
        return "clear", "info"
    return "triggered", "critical" if critical else "warning"


def _status_text(status: FlagStatus, severity: Severity, critical_rule: str) -> str:
    if status == "clear":
        return "Clear."
    if severity == "critical":
        return f"Triggered (critical: {critical_rule})."
    return "Triggered."


def _insufficient(
    code: FlagCode, title: str, threshold: float, unit: FlagUnit, why: str
) -> QualityFlag:
    return QualityFlag(
        code=code,
        title=title,
        status="insufficient_data",
        severity="info",
        observed=None,
        threshold=threshold,
        unit=unit,
        detail=_sentence(f"Insufficient data: {why}"),
    )


def _missing_why(pairs: Sequence[tuple[str | None, _Resolved]]) -> str | None:
    """Grouped reasons for the slots whose value is missing, or ``None`` when all present."""
    grouped: dict[str, list[str]] = {}
    for period, resolved in pairs:
        if resolved.value is None:
            grouped.setdefault(resolved.reason or "not available", []).append(period or "n/a")
    if not grouped:
        return None
    return "; ".join(f"{why} ({', '.join(periods)})" for why, periods in grouped.items())


def _spread_flag(
    code: FlagCode,
    title: str,
    item_name: str,
    item_key: str,
    cur: dict[str, _Resolved],
    yoy: dict[str, _Resolved],
    cur_p: str | None,
    yoy_p: str | None,
) -> QualityFlag:
    threshold = FLAG_SPREAD_BPS_THRESHOLD
    if cur_p is None or yoy_p is None or not cur or not yoy:
        return _insufficient(code, title, threshold, "bps", "no current / year-ago period pair")
    item_c, item_p = cur[item_key], yoy[item_key]
    rev_c, rev_p = cur["revenue"], yoy["revenue"]
    why = _missing_why([(cur_p, item_c), (yoy_p, item_p), (cur_p, rev_c), (yoy_p, rev_p)])
    if why:
        return _insufficient(code, title, threshold, "bps", why)
    assert item_c.value is not None and item_p.value is not None
    assert rev_c.value is not None and rev_p.value is not None
    item_growth = pct_change(item_c.value, item_p.value, ndigits=None)
    rev_growth = pct_change(rev_c.value, rev_p.value, ndigits=None)
    if item_growth is None or rev_growth is None:
        zero = item_name if item_growth is None else "revenue"
        return _insufficient(
            code, title, threshold, "bps", f"year-ago ({yoy_p}) {zero} is 0, growth undefined"
        )
    spread = _round((item_growth - rev_growth) * 100.0)
    assert spread is not None
    status, severity = _severity(spread > threshold, spread > CRITICAL_MULTIPLE * threshold)
    detail = (
        f"{_upper_first(item_name)} changed {_fmt_num(_round(item_growth) or 0.0, signed=True)}% "
        f"YoY ({yoy_p} {_fmt_usd(item_p.value)} -> {cur_p} {_fmt_usd(item_c.value)}) vs "
        f"revenue {_fmt_num(_round(rev_growth) or 0.0, signed=True)}% "
        f"({_fmt_usd(rev_p.value)} -> {_fmt_usd(rev_c.value)}): spread "
        f"{_fmt_num(spread, signed=True)} bps vs the {_fmt_num(threshold)} bps threshold. "
        + _status_text(status, severity, f"spread > {_fmt_num(CRITICAL_MULTIPLE * threshold)} bps")
    )
    return QualityFlag(
        code=code,
        title=title,
        status=status,
        severity=severity,
        observed=spread,
        threshold=threshold,
        unit="bps",
        detail=detail,
    )


def _fcf_conversion_flag(cur: dict[str, _Resolved], cur_p: str | None) -> QualityFlag:
    code: FlagCode = "fcf_conversion_low"
    title = "Low free-cash-flow conversion"
    threshold = FLAG_FCF_CONVERSION_MIN_PCT
    if cur_p is None or not cur:
        return _insufficient(code, title, threshold, "%", "no current period")
    fcf, ni = cur["free_cash_flow"], cur["net_income"]
    if ni.value is not None and ni.value <= 0:
        return QualityFlag(
            code=code,
            title=title,
            status="clear",
            severity="info",
            observed=None,
            threshold=threshold,
            unit="%",
            detail=(
                f"Not applicable: net income not positive ({cur_p} net income "
                f"{_fmt_usd(ni.value)}); FCF conversion is only evaluated when net income > 0."
            ),
        )
    why = _missing_why([(cur_p, fcf), (cur_p, ni)])
    if why:
        return _insufficient(code, title, threshold, "%", why)
    assert fcf.value is not None and ni.value is not None
    ratio = safe_div(fcf.value, ni.value)
    conversion = _round(None if ratio is None else ratio * 100.0)
    if conversion is None:
        return _insufficient(code, title, threshold, "%", "FCF conversion not computable")
    status, severity = _severity(conversion < threshold, conversion < threshold / CRITICAL_MULTIPLE)
    ocf, capex = cur["operating_cash_flow"], cur["capex"]
    fcf_parts = ""
    if ocf.value is not None and capex.value is not None:
        fcf_parts = f" (OCF {_fmt_usd(ocf.value)} - capex {_fmt_usd(capex.value)})"
    detail = (
        f"{cur_p} free cash flow {_fmt_usd(fcf.value)}{fcf_parts} / net income "
        f"{_fmt_usd(ni.value)} = {_fmt_num(conversion)}% vs the {_fmt_num(threshold)}% minimum. "
        + _status_text(
            status, severity, f"below {_fmt_num(threshold / CRITICAL_MULTIPLE)}%, half the minimum"
        )
    )
    return QualityFlag(
        code=code,
        title=title,
        status=status,
        severity=severity,
        observed=conversion,
        threshold=threshold,
        unit="%",
        detail=detail,
    )


def _dilution_flag(
    cur: dict[str, _Resolved],
    yoy: dict[str, _Resolved],
    cur_p: str | None,
    yoy_p: str | None,
    *,
    split_ratio: float | None = None,
) -> QualityFlag:
    code: FlagCode = "share_dilution"
    title = "Share-count dilution"
    threshold = FLAG_DILUTION_YOY_PCT
    if cur_p is None or yoy_p is None or not cur or not yoy:
        return _insufficient(code, title, threshold, "%", "no current / year-ago period pair")
    shares_c, shares_p = cur["diluted_shares"], yoy["diluted_shares"]
    why = _missing_why([(cur_p, shares_c), (yoy_p, shares_p)])
    if why:
        return _insufficient(code, title, threshold, "%", why)
    assert shares_c.value is not None and shares_p.value is not None
    growth = pct_change(shares_c.value, shares_p.value)
    if growth is None:
        return _insufficient(code, title, threshold, "%", f"{yoy_p} diluted share count is 0")
    if split_ratio is not None:
        return _insufficient(
            code,
            title,
            threshold,
            "%",
            f"diluted weighted-average shares changed {_fmt_num(growth, signed=True)}% YoY "
            f"({yoy_p} {_fmt_shares(shares_p.value)} -> {cur_p} {_fmt_shares(shares_c.value)}), "
            f"a {_fmt_ratio(split_ratio)} change that looks like a stock split rather than "
            "dilution, so the two counts are probably on different share bases (see the "
            "possible stock split warning)",
        )
    status, severity = _severity(growth > threshold, growth > CRITICAL_MULTIPLE * threshold)
    detail = (
        f"Diluted weighted-average shares changed {_fmt_num(growth, signed=True)}% YoY "
        f"({yoy_p} {_fmt_shares(shares_p.value)} -> {cur_p} {_fmt_shares(shares_c.value)}) vs "
        f"the {_fmt_num(threshold)}% threshold. "
        + _status_text(status, severity, f"> {_fmt_num(CRITICAL_MULTIPLE * threshold)}%")
    )
    return QualityFlag(
        code=code,
        title=title,
        status=status,
        severity=severity,
        observed=growth,
        threshold=threshold,
        unit="%",
        detail=detail,
    )


def _sbc_flag(cur: dict[str, _Resolved], cur_p: str | None) -> QualityFlag:
    code: FlagCode = "sbc_excessive"
    title = "Excessive stock-based compensation"
    if cur_p is None or not cur:
        return _insufficient(code, title, FLAG_SBC_PCT_REVENUE, "%", "no current period")
    sbc, revenue, fcf = cur["sbc"], cur["revenue"], cur["free_cash_flow"]
    if sbc.value is None:
        why = _missing_why([(cur_p, sbc)]) or "stock-based compensation not available"
        return _insufficient(code, title, FLAG_SBC_PCT_REVENUE, "%", why)

    legs: list[tuple[str, float, float]] = []  # (leg name, observed %, threshold %)
    texts: list[str] = []
    pct_rev = cur["sbc_pct_revenue"].value
    if pct_rev is not None:
        pct_rev = _round(pct_rev)
        assert pct_rev is not None and revenue.value is not None
        legs.append(("revenue", pct_rev, FLAG_SBC_PCT_REVENUE))
        texts.append(
            f"{_fmt_num(pct_rev)}% of revenue {_fmt_usd(revenue.value)} "
            f"(threshold {_fmt_num(FLAG_SBC_PCT_REVENUE)}%)"
        )
    else:
        texts.append(f"revenue leg not evaluated ({cur['sbc_pct_revenue'].reason})")
    pct_fcf = cur["sbc_pct_fcf"].value
    if pct_fcf is not None:
        pct_fcf = _round(pct_fcf)
        assert pct_fcf is not None and fcf.value is not None
        legs.append(("FCF", pct_fcf, FLAG_SBC_PCT_FCF))
        texts.append(
            f"{_fmt_num(pct_fcf)}% of free cash flow {_fmt_usd(fcf.value)} "
            f"(threshold {_fmt_num(FLAG_SBC_PCT_FCF)}%)"
        )
    elif fcf.value is not None and fcf.value <= 0:
        texts.append(
            f"FCF leg not evaluated because free cash flow is not positive ({_fmt_usd(fcf.value)})"
        )
    else:
        texts.append(f"FCF leg not evaluated ({fcf.reason or 'free cash flow not available'})")

    head = f"{cur_p} stock-based compensation {_fmt_usd(sbc.value)}: " + "; ".join(texts) + "."
    if not legs:
        return _insufficient(code, title, FLAG_SBC_PCT_REVENUE, "%", head)
    triggered_legs = [leg for leg in legs if leg[1] > leg[2]]
    chosen = max(triggered_legs, key=lambda leg: leg[1] / leg[2]) if triggered_legs else legs[0]
    name, observed, threshold = chosen
    critical = any(leg[1] > CRITICAL_MULTIPLE * leg[2] for leg in triggered_legs)
    status, severity = _severity(bool(triggered_legs), critical)
    leg_text = f" Observed value is the {name} leg." if len(legs) > 1 or triggered_legs else ""
    detail = (
        head
        + leg_text
        + " "
        + _status_text(
            status,
            severity,
            f"> {_fmt_num(CRITICAL_MULTIPLE * FLAG_SBC_PCT_REVENUE)}% of revenue or "
            f"> {_fmt_num(CRITICAL_MULTIPLE * FLAG_SBC_PCT_FCF)}% of FCF",
        )
    )
    return QualityFlag(
        code=code,
        title=title,
        status=status,
        severity=severity,
        observed=observed,
        threshold=threshold,
        unit="%",
        detail=detail,
    )


def _quality_flags(
    cur: dict[str, _Resolved],
    yoy: dict[str, _Resolved],
    cur_p: str | None,
    yoy_p: str | None,
    *,
    yoy_split_ratio: float | None = None,
) -> list[QualityFlag]:
    return [
        _spread_flag(
            "ar_outpacing_revenue",
            "Receivables growing faster than revenue",
            "accounts receivable",
            "accounts_receivable",
            cur,
            yoy,
            cur_p,
            yoy_p,
        ),
        _spread_flag(
            "inventory_outpacing_revenue",
            "Inventory growing faster than revenue",
            "inventory",
            "inventory",
            cur,
            yoy,
            cur_p,
            yoy_p,
        ),
        _fcf_conversion_flag(cur, cur_p),
        _dilution_flag(cur, yoy, cur_p, yoy_p, split_ratio=yoy_split_ratio),
        _sbc_flag(cur, cur_p),
    ]


# ---------------------------------------------------------------------------
# Period tables
# ---------------------------------------------------------------------------

#: Rows of ``raw_period_table`` / ``annual_period_table`` (keys from ``METRIC_SPECS``).
PERIOD_TABLE_KEYS: tuple[str, ...] = (
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "eps_diluted",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "operating_cash_flow",
    "capex",
    "free_cash_flow",
    "sbc",
    "diluted_shares",
)


def _period_table(engine: _Engine, periods: Sequence[str]) -> PeriodTable:
    rows: list[PeriodTableRow] = []
    per_period = [engine.items(p) for p in periods]
    for key in PERIOD_TABLE_KEYS:
        spec = METRIC_SPECS[key]
        values = [items[key].value for items in per_period]
        if spec.unit in _DERIVED_UNITS:
            values = [_round(v) for v in values]
        rows.append(PeriodTableRow(key=key, name=spec.name, unit=spec.unit, values=values))
    return PeriodTable(periods=list(periods), rows=rows)


def _label_key(label: str) -> tuple[int, int]:
    """Chronological sort key: ``"Q3 2026" -> (2026, 3)``; ``"FY 2025" -> (2025, 4)`` (a fiscal
    year ends with its Q4)."""
    m = PERIOD_LABEL_RE.match(label)
    if m is None:
        raise ValueError(f"not a period label: {label}")
    return int(m.group(2)), 4 if m.group(1) == "FY" else int(m.group(1)[1])


def _anchored_periods(
    periods: Sequence[str], anchor: str | None, limit: int
) -> tuple[list[str], list[str]]:
    """``(kept, later)``: the newest ``limit`` periods ending at or before ``anchor`` (newest
    first) and the periods dropped because they end after it. ``anchor=None`` keeps the newest
    ``limit`` periods."""
    ordered = sorted(
        dict.fromkeys(p for p in periods if is_period_label(p)), key=_label_key, reverse=True
    )
    if anchor is None or not is_period_label(anchor):
        return ordered[:limit], []
    key = _label_key(anchor)
    later = [p for p in ordered if _label_key(p) > key]
    kept = [p for p in ordered if _label_key(p) <= key][:limit]
    return kept, later


def _truncation_note(
    kept: Sequence[str], later: Sequence[str], anchor: str, limit: int, *, unit: str, table: str
) -> str | None:
    """Info text when anchoring dropped later periods and left fewer than ``limit``."""
    if not later or len(kept) >= limit:
        return None
    many = len(later) > 1
    dropped = f"{len(later)} later {unit}{'s' if many else ''} ({', '.join(reversed(later))})"
    if len(kept) > 1:
        shown = f"{len(kept)} {unit}s ({kept[-1]} to {kept[0]})"
    else:
        shown = f"1 {unit} ({kept[0]})" if kept else f"no {unit}s"
    return (
        f"The {table} is anchored to the analyzed period ({anchor}): {dropped} in the "
        f"statement data {'are' if many else 'is'} left out because {'they' if many else 'it'} "
        f"ended after the analyzed period, so the table shows {shown} instead of {limit}."
    )


# ---------------------------------------------------------------------------
# Cross-period consistency: composition and stock splits
# ---------------------------------------------------------------------------

#: Summed metrics whose composition is compared before a delta is computed.
_COMPOSED_KEYS: tuple[str, ...] = ("cash_and_st_investments", "total_debt")


def _describe_parts(parts: Sequence[str]) -> str:
    if len(parts) == 1:
        return f"{parts[0]} only"
    return " plus ".join(parts)


def _composition_check(
    label: str,
    cur_p: str,
    other_p: str,
    cur: dict[str, _Resolved],
    other: dict[str, _Resolved],
    suppressed: dict[str, dict[str, str]],
    warnings: _Warnings,
) -> None:
    """Suppress ``label`` deltas whose two periods are not built from the same line items."""
    net_name = METRIC_SPECS["net_cash"].name
    for key in _COMPOSED_KEYS:
        a, b = cur[key], other[key]
        if a.value is None or b.value is None or set(a.parts) == set(b.parts):
            continue
        name = METRIC_SPECS[key].name
        why = (
            f"{cur_p} {name} includes {_describe_parts(a.parts)}, but {other_p} includes "
            f"{_describe_parts(b.parts)}"
        )
        suppressed.setdefault(key, {})[label] = f"{why}, so the two totals are not comparable"
        reasons = suppressed.setdefault("net_cash", {})
        net_why = f"{name} is not built from the same line items in {cur_p} and {other_p}"
        reasons[label] = f"{reasons[label]}; {net_why}" if label in reasons else net_why
        warnings.add(
            "inconsistent_composition",
            f"{why}. The {label} change in {name} (and in {net_name}) is n/a because the two "
            "totals are not built from the same line items; the missing component may have "
            "been left out of the statement data rather than be zero.",
        )


def _split_ratio(
    shares_new: float | None,
    shares_old: float | None,
    eps_new: float | None,
    eps_old: float | None,
) -> float | None:
    """``shares_new / shares_old`` when the pair looks like a stock split (or reverse split)
    that only one side is restated for, else ``None``.

    Signature: the share counts differ by a split-like factor (3-for-2 or 5-for-2 within
    ``_SPLIT_HALF_TOLERANCE``, a whole number >= 2 within ``_SPLIT_WHOLE_TOLERANCE``; at least
    ``_SPLIT_MIN_RATIO``) and diluted EPS moved the opposite way (fell when the count rose,
    rose when it fell). EPS x shares is about net income, which a split does not move, so the
    per-share figure moves inversely; issuance that funds earnings (an accretive deal) does
    not. When EPS cannot tell (missing, zero or changing sign) only ratios of at least
    ``_SPLIT_MIN_RATIO_NO_EPS`` within ``_SPLIT_WHOLE_TOLERANCE_NO_EPS`` of a whole number
    count, so IPO-year conversions and large issuances are not read as splits.
    """
    if shares_new is None or shares_old is None or shares_new <= 0 or shares_old <= 0:
        return None
    ratio = shares_new / shares_old
    big = max(ratio, 1.0 / ratio)
    if big < _SPLIT_MIN_RATIO:
        return None
    whole = float(max(2, round(big)))
    near_factor = abs(big / whole - 1.0) <= _SPLIT_WHOLE_TOLERANCE or any(
        abs(big / k - 1.0) <= _SPLIT_HALF_TOLERANCE for k in _SPLIT_HALF_FACTORS
    )
    if not near_factor:
        return None
    if eps_new is not None and eps_old is not None and eps_new * eps_old > 0:
        eps_ratio = eps_new / eps_old  # same sign: positive
        moved_inversely = eps_ratio < 1.0 if ratio > 1 else eps_ratio > 1.0
        return ratio if moved_inversely else None
    if big < _SPLIT_MIN_RATIO_NO_EPS or abs(big / whole - 1.0) > _SPLIT_WHOLE_TOLERANCE_NO_EPS:
        return None
    return ratio


def _split_message(
    older: str,
    newer: str,
    values: tuple[float, float, float | None, float | None],
    consequences: Sequence[str],
) -> str:
    shares_new, shares_old, eps_new, eps_old = values
    ratio = shares_new / shares_old
    change = pct_change(shares_new, shares_old)
    eps_text = ""
    if eps_new is not None and eps_old is not None:
        eps_text = f" while diluted EPS went from {_fmt_eps(eps_old)} to {_fmt_eps(eps_new)}"
    text = (
        f"Possible stock split between {older} and {newer}: diluted weighted-average shares "
        f"went from {_fmt_shares(shares_old)} to {_fmt_shares(shares_new)} "
        f"({_fmt_ratio(ratio)}){eps_text}. Per-share values and share counts on either side "
        "are probably on different bases (one restated for the split, one not), so they are "
        "not comparable."
    )
    if consequences:
        text += f" {' '.join(consequences)}"
    if change is not None:
        text += (
            " Check the filing for a stock split; if none occurred, the share count really "
            f"changed by {_fmt_num(round(change, 1), signed=True)}%."
        )
    return text


def _table_split_pairs(
    table: PeriodTable,
) -> list[tuple[str, str, tuple[float, float, float | None, float | None]]]:
    """Adjacent periods of a trend table (skipping gaps) with a split signature."""
    rows = {row.key: row.values for row in table.rows}
    shares, eps = rows.get("diluted_shares", []), rows.get("eps_diluted", [])
    present = [i for i, v in enumerate(shares) if v is not None]
    pairs = []
    for newer_i, older_i in itertools.pairwise(present):
        s_new, s_old = shares[newer_i], shares[older_i]
        e_new, e_old = eps[newer_i], eps[older_i]
        assert s_new is not None and s_old is not None
        if _split_ratio(s_new, s_old, e_new, e_old) is not None:
            pairs.append(
                (table.periods[older_i], table.periods[newer_i], (s_new, s_old, e_new, e_old))
            )
    return pairs


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


class _Warnings:
    """Deduplicated warnings; missing line items aggregated to one warning per item."""

    def __init__(self) -> None:
        self._general: dict[tuple[str, str], WarningSeverity] = {}
        self._missing: dict[tuple[str, str], list[str]] = {}
        self._issues: dict[tuple[str, str], WarningSeverity] = {}

    def add(self, code: str, message: str, severity: WarningSeverity = "warning") -> None:
        self._general.setdefault((code, message), severity)

    def collect(self, period: str, items: dict[str, _Resolved]) -> None:
        for resolved in items.values():
            for name, where in resolved.missing:
                periods = self._missing.setdefault((name, where), [])
                if period not in periods:
                    periods.append(period)
            for issue in resolved.issues:
                self._issues.setdefault((issue.code, issue.message), issue.severity)

    def build(self) -> list[AnalysisWarning]:
        out = [
            AnalysisWarning(source="metrics", code=c, message=m, severity=s)
            for (c, m), s in self._general.items()
        ]
        for (name, where), periods in self._missing.items():
            out.append(
                AnalysisWarning(
                    source="metrics",
                    code="missing_line_item",
                    message=(
                        f"{_upper_first(name)} not found in the {where} for "
                        f"{', '.join(periods)}; metrics that depend on it are n/a "
                        "(missing values are never zero-filled)."
                    ),
                )
            )
        out.extend(
            AnalysisWarning(source="metrics", code=c, message=m, severity=s)
            for (c, m), s in self._issues.items()
        )
        for warning in out:
            logger.debug("%s", warning)
        return out


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _engine_for(
    income: _Statement,
    balance: _Statement,
    cash_flow: _Statement,
    *,
    annual_balance: _Statement | None = None,
    annual_income: _Statement | None = None,
) -> _Engine:
    balance_source: _Source = (
        _Q4BalanceFallback(balance, annual_balance) if annual_balance is not None else balance
    )
    return _Engine(income, balance_source, cash_flow, annual_income=annual_income)


def _table_periods(income: _Statement, cash_flow: _Statement) -> list[str]:
    return list(income.periods or cash_flow.periods)


def _resolve_current(
    requested: str | None,
    reference: _Statement,
    fallbacks: Sequence[_Statement],
    warnings: _Warnings,
) -> str | None:
    available = reference.periods or next((s.periods for s in fallbacks if s.periods), [])
    # Newest by label, not by column position (frames are newest-first by contract only).
    available = sorted(available, key=_label_key, reverse=True)
    where = reference.name if reference.periods else "available statements"
    if requested is not None and requested in available:
        return requested
    newest = available[0] if available else None
    if requested is not None:
        if newest is not None:
            warnings.add(
                "period_not_found",
                f"Requested current period '{requested}' is not a column of the {where} "
                f"(available: {', '.join(available)}); using the newest period '{newest}'.",
            )
            return newest
        if is_period_label(requested):
            return requested
        warnings.add("period_not_found", f"Requested current period '{requested}' is invalid.")
    return newest


def compute_financial_summary(
    income: pd.DataFrame | None,
    balance_sheet: pd.DataFrame | None,
    cash_flow: pd.DataFrame | None,
    *,
    annual_income: pd.DataFrame | None = None,
    annual_balance_sheet: pd.DataFrame | None = None,
    annual_cash_flow: pd.DataFrame | None = None,
    period_basis: PeriodBasis = "quarterly",
    current_period: str | None = None,
) -> FinancialSummary:
    """Compute every catalog metric, the 5 quality flags and the period tables.

    ``period_basis="quarterly"``: ``income``/``balance_sheet``/``cash_flow`` are the quarterly
    frames; current = ``current_period`` or the newest quarterly column; QoQ vs the previous
    fiscal quarter label, YoY vs the same quarter a year earlier (label arithmetic, never
    column position). ``period_basis="annual"``: metrics use the annual frames (FY vs prior
    FY, no QoQ). The quarterly frames always feed ``raw_period_table`` and the annual frames
    feed ``annual_period_table`` when given; both tables end at the analyzed period.
    """
    if period_basis not in ("quarterly", "annual"):
        raise ValueError(f"period_basis must be 'quarterly' or 'annual', got '{period_basis}'")
    warnings = _Warnings()
    q_inc = _Statement(income, "quarterly income statement")
    q_bs = _Statement(balance_sheet, "quarterly balance sheet")
    q_cf = _Statement(cash_flow, "quarterly cash flow statement")
    a_inc = _Statement(annual_income, "annual income statement")
    a_bs = _Statement(annual_balance_sheet, "annual balance sheet")
    a_cf = _Statement(annual_cash_flow, "annual cash flow statement")

    quarterly_engine = _engine_for(q_inc, q_bs, q_cf, annual_balance=a_bs, annual_income=a_inc)
    annual_engine = _engine_for(a_inc, a_bs, a_cf)

    if period_basis == "quarterly":
        engine, frames, frequency = quarterly_engine, (q_inc, q_bs, q_cf), "quarterly"
    else:
        engine, frames, frequency = annual_engine, (a_inc, a_bs, a_cf), "annual"
    for statement in frames:
        if not statement.provided:
            warnings.add(
                "missing_statement",
                f"The {statement.name} was not provided (or has no period columns); "
                "metrics from it are n/a.",
            )

    current = _resolve_current(current_period, frames[0], (frames[2], frames[1]), warnings)
    if period_basis == "quarterly":
        prior_qoq = prior_quarter_label(current) if current else None
    else:
        prior_qoq = None
    prior_yoy = year_ago_label(current) if current else None
    if current is None:
        warnings.add(
            "no_statement_data",
            f"No {frequency} statement periods are available; every metric is n/a.",
        )

    roles = (("current", current), ("prior quarter", prior_qoq), ("year-ago", prior_yoy))
    for role, period in roles:
        if period is None:
            continue
        for statement, source in zip(
            frames, (engine.income, engine.balance, engine.cash_flow), strict=True
        ):
            if statement.provided and not source.has(period):
                warnings.add(
                    "period_not_found",
                    f"{period} ({role} period) is not a column of the {statement.name}; "
                    "metrics that need it are n/a.",
                )

    cur_items, qoq_items, yoy_items = (engine.items(p) for _, p in roles)
    for _, period in roles:
        if period is not None:
            warnings.collect(period, engine.items(period))

    # Cross-period checks: deltas of unlike totals / split-distorted per-share data are n/a.
    suppressed: dict[str, dict[str, str]] = {}
    split_pairs: dict[tuple[str, str], tuple[float, float, float | None, float | None]] = {}
    split_labels: dict[tuple[str, str], list[str]] = {}
    yoy_split_ratio: float | None = None
    for label, period, items in (("QoQ", prior_qoq, qoq_items), ("YoY", prior_yoy, yoy_items)):
        if current is None or period is None or not items:
            continue
        _composition_check(label, current, period, cur_items, items, suppressed, warnings)
        shares_c, shares_p = cur_items["diluted_shares"].value, items["diluted_shares"].value
        eps_c, eps_p = cur_items["eps_diluted"].value, items["eps_diluted"].value
        ratio = _split_ratio(shares_c, shares_p, eps_c, eps_p)
        if ratio is None:
            continue
        assert shares_c is not None and shares_p is not None
        why = (
            f"possible stock split (diluted shares {_fmt_ratio(ratio)} between {period} and "
            f"{current}; the per-share bases probably differ)"
        )
        for key in ("eps_diluted", "diluted_shares"):
            suppressed.setdefault(key, {})[label] = why
        split_pairs[(period, current)] = (shares_c, shares_p, eps_c, eps_p)
        split_labels.setdefault((period, current), []).append(label)
        if label == "YoY":
            yoy_split_ratio = ratio

    groups: dict[MetricGroup, list[MetricValue]] = {
        "income": [],
        "cash_flow": [],
        "capital_allocation": [],
        "balance_sheet": [],
    }
    empty = _Resolved(reason="period not available")
    for spec in METRIC_CATALOG:
        groups[spec.group].append(
            _build_metric(
                spec,
                current,
                prior_qoq,
                prior_yoy,
                cur_items.get(spec.key, empty),
                qoq_items.get(spec.key, empty),
                yoy_items.get(spec.key, empty),
                suppressed=suppressed.get(spec.key),
            )
        )

    # Trend tables end at the analyzed period (never show later quarters / fiscal years).
    quarters, later_quarters = _anchored_periods(
        _table_periods(q_inc, q_cf), current, TABLE_QUARTERS
    )
    raw_table = _period_table(quarterly_engine, quarters)
    tables = [raw_table]
    notes = [
        (
            quarters,
            later_quarters,
            TABLE_QUARTERS,
            "quarter",
            "quarterly trend table (raw_period_table)",
        )
    ]
    annual_table: PeriodTable | None = None
    if a_inc.provided or a_cf.provided or a_bs.provided:
        years, later_years = _anchored_periods(_table_periods(a_inc, a_cf), current, TABLE_YEARS)
        annual_table = _period_table(annual_engine, years)
        tables.append(annual_table)
        notes.append(
            (
                years,
                later_years,
                TABLE_YEARS,
                "fiscal year",
                "annual trend table (annual_period_table)",
            )
        )
    for kept, later, limit, unit, table_name in notes:
        note = (
            _truncation_note(kept, later, current, limit, unit=unit, table=table_name)
            if current is not None
            else None
        )
        if note:
            warnings.add("period_table_truncated", note, "info")

    for table in tables:
        for older, newer, values in _table_split_pairs(table):
            split_pairs.setdefault((older, newer), values)
    for (older, newer), values in split_pairs.items():
        labels = split_labels.get((older, newer), [])
        consequences = []
        if labels:
            consequences.append(
                f"The {' and '.join(labels)} changes in diluted EPS and diluted shares are not "
                "computed"
                + (" and the share-dilution flag is not evaluated." if "YoY" in labels else ".")
            )
        warnings.add("possible_stock_split", _split_message(older, newer, values, consequences))

    summary = FinancialSummary(
        period_basis=period_basis,
        current_period=current,
        prior_qoq_period=prior_qoq,
        prior_yoy_period=prior_yoy,
        income=groups["income"],
        cash_flow=groups["cash_flow"],
        capital_allocation=groups["capital_allocation"],
        balance_sheet=groups["balance_sheet"],
        quality_flags=_quality_flags(
            cur_items, yoy_items, current, prior_yoy, yoy_split_ratio=yoy_split_ratio
        ),
        raw_period_table=raw_table,
        annual_period_table=annual_table,
        warnings=warnings.build(),
    )
    logger.debug(
        "financial summary: basis=%s current=%s qoq=%s yoy=%s warnings=%d",
        period_basis,
        current,
        prior_qoq,
        prior_yoy,
        len(summary.warnings),
    )
    return summary


def _to_frame(table: StatementTable | None) -> pd.DataFrame | None:
    return None if table is None else table.to_dataframe()


def summarize_statements(
    statements: FinancialStatements,
    *,
    period_basis: PeriodBasis = "quarterly",
    current_period: str | None = None,
) -> FinancialSummary:
    """Convenience wrapper: convert each ``StatementTable`` to a frame and call
    ``compute_financial_summary``."""
    return compute_financial_summary(
        _to_frame(statements.income_quarterly),
        _to_frame(statements.balance_sheet_quarterly),
        _to_frame(statements.cash_flow_quarterly),
        annual_income=_to_frame(statements.income_annual),
        annual_balance_sheet=_to_frame(statements.balance_sheet_annual),
        annual_cash_flow=_to_frame(statements.cash_flow_annual),
        period_basis=period_basis,
        current_period=current_period,
    )
