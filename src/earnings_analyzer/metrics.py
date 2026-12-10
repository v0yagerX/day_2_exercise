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

Rounding: derived ``%``/``x`` values and all deltas are rounded to 4 decimals; reported raw
values (and exact USD sums/differences of them) are left unrounded.

Quality-flag severity: ``triggered`` flags are ``warning``, or ``critical`` when the observed
value is beyond 2x the threshold distance from zero: more than twice an upper-bound threshold
(spread > 1,000 bps, dilution > 4 %, SBC > 30 % of revenue or > 100 % of FCF), or less than
half of the FCF-conversion minimum (< 35 %). ``clear``/``insufficient_data`` flags are ``info``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, TypeVar

import pandas as pd

from earnings_analyzer.models import (
    FLAG_DILUTION_YOY_PCT,
    FLAG_FCF_CONVERSION_MIN_PCT,
    FLAG_SBC_PCT_FCF,
    FLAG_SBC_PCT_REVENUE,
    FLAG_SPREAD_BPS_THRESHOLD,
    METRIC_CATALOG,
    METRIC_SPECS,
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
    StatementTable,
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

_T = TypeVar("_T")
FlagUnit = Literal["bps", "%"]
#: A note fragment and the period it applies to (``None``: the text names its own period).
_Remark = tuple[str, str | None]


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
    "short-term borrowings", ("ShortTermBorrowings", "CommercialPaper"), warn=False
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
    #: Extra ``(code, message)`` warnings (e.g. zero denominators).
    issues: tuple[tuple[str, str], ...] = ()

    def with_remark(self, text: str, period: str | None = None) -> _Resolved:
        return replace(self, remarks=_unique([*self.remarks, (text, period)]))


def _unique(items: Iterable[_T]) -> tuple[_T, ...]:
    return tuple(dict.fromkeys(items))


def _derived(
    value: float | None,
    inputs: Sequence[_Resolved],
    *,
    source: str | None = None,
    reason: str | None = None,
    remarks: Sequence[_Remark] = (),
    issues: Sequence[tuple[str, str]] = (),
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
        issues: tuple[tuple[str, str], ...] = ()
        if warn_non_positive:
            issues = (
                (
                    "not_meaningful",
                    f"{denominator_name.capitalize()} is {_fmt_num(denominator.value)} for "
                    f"{period}; ratios over it are None (no division by a non-positive "
                    "denominator).",
                ),
            )
        return _derived(None, inputs, reason=reason, issues=issues)
    ratio = safe_div(numerator.value, denominator.value)
    return _derived(None if ratio is None else ratio * scale, inputs)


class _Engine:
    """Computes every line item and catalog metric for one period of a set of frames."""

    def __init__(self, income: _Source, balance: _Source, cash_flow: _Source) -> None:
        self.income = income
        self.balance = balance
        self.cash_flow = cash_flow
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
        if combined.value is not None or not bs.has(period):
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
            return _derived(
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
        return _derived(cash.value + sti.value, (cash, sti), source=f"{cash.source} + {sti.source}")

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

        if total.value is not None:
            parts = [total]
            remarks.append((f"{total.source} already includes current maturities", None))
            if borrowings.value is None:
                remarks.append((_NO_BORROWINGS, period))
            elif not borrowings_duplicate():
                parts.append(borrowings)
            return self._sum(parts, remarks)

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
            parts.append(debt_current)
            remarks.append(
                (
                    "DebtCurrent used for current debt (current maturities + short-term "
                    "borrowings)",
                    None,
                )
            )
            return self._sum(parts, remarks)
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
        return self._sum(parts, remarks)

    @staticmethod
    def _sum(parts: Sequence[_Resolved], remarks: Sequence[_Remark]) -> _Resolved:
        values = [p.value for p in parts if p.value is not None]
        return _derived(
            math.fsum(values),
            parts,
            source=" + ".join(str(p.source) for p in parts),
            remarks=remarks,
        )

    # -- everything for one period ------------------------------------------

    def _compute(self, period: str) -> dict[str, _Resolved]:
        inc, bs, cf = self.income, self.balance, self.cash_flow
        revenue = inc.find(_REVENUE, period)
        gross_profit = self._gross_profit(period, revenue)
        operating_income = inc.find(_OPERATING_INCOME, period)
        net_income = inc.find(_NET_INCOME, period)
        eps = inc.find(_EPS_DILUTED, period)
        if eps.value is not None and period.startswith("Q4 "):
            eps = eps.with_remark(
                "Q4 EPS in SEC company facts is usually derived by edgartools "
                "(Q4 net income / estimated weighted shares) rather than reported",
                period,
            )
        shares = inc.find(_DILUTED_SHARES, period)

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
            net_cash = _derived(cash_sti.value - total_debt.value, (cash_sti, total_debt))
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
) -> MetricValue:
    qoq_delta = _delta(spec, current.value, prior_qoq.value)
    yoy_delta = _delta(spec, current.value, prior_yoy.value)
    delta_remarks: list[str] = []
    for label, delta, prior, period in (
        ("QoQ", qoq_delta, prior_qoq.value, prior_qoq_period),
        ("YoY", yoy_delta, prior_yoy.value, prior_yoy_period),
    ):
        if delta is None and current.value is not None and prior == 0:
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
        f"{item_name.capitalize()} changed {_fmt_num(_round(item_growth) or 0.0, signed=True)}% "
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
        _dilution_flag(cur, yoy, cur_p, yoy_p),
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


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


class _Warnings:
    """Deduplicated warnings; missing line items aggregated to one warning per item."""

    def __init__(self) -> None:
        self._general: dict[tuple[str, str], None] = {}
        self._missing: dict[tuple[str, str], list[str]] = {}
        self._issues: dict[tuple[str, str], None] = {}

    def add(self, code: str, message: str) -> None:
        self._general.setdefault((code, message), None)

    def collect(self, period: str, items: dict[str, _Resolved]) -> None:
        for resolved in items.values():
            for name, where in resolved.missing:
                periods = self._missing.setdefault((name, where), [])
                if period not in periods:
                    periods.append(period)
            for issue in resolved.issues:
                self._issues.setdefault(issue, None)

    def build(self) -> list[AnalysisWarning]:
        out = [AnalysisWarning(source="metrics", code=c, message=m) for c, m in self._general]
        for (name, where), periods in self._missing.items():
            out.append(
                AnalysisWarning(
                    source="metrics",
                    code="missing_line_item",
                    message=(
                        f"{name.capitalize()} not found in the {where} for "
                        f"{', '.join(periods)}; metrics that depend on it are None "
                        "(missing values are never zero-filled)."
                    ),
                )
            )
        out.extend(AnalysisWarning(source="metrics", code=c, message=m) for c, m in self._issues)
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
) -> _Engine:
    balance_source: _Source = (
        _Q4BalanceFallback(balance, annual_balance) if annual_balance is not None else balance
    )
    return _Engine(income, balance_source, cash_flow)


def _table_periods(income: _Statement, cash_flow: _Statement) -> list[str]:
    return list(income.periods or cash_flow.periods)


def _resolve_current(
    requested: str | None,
    reference: _Statement,
    fallbacks: Sequence[_Statement],
    warnings: _Warnings,
) -> str | None:
    available = reference.periods or next((s.periods for s in fallbacks if s.periods), [])
    where = reference.name if reference.periods else "available statements"
    if requested is not None and requested in available:
        return requested
    newest = available[0] if available else None
    if requested is not None:
        if newest is not None:
            warnings.add(
                "period_not_found",
                f"Requested current period {requested!r} is not a column of the {where} "
                f"(available: {', '.join(available)}); using the newest period {newest!r}.",
            )
            return newest
        if is_period_label(requested):
            return requested
        warnings.add("period_not_found", f"Requested current period {requested!r} is invalid.")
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
    feed ``annual_period_table`` when given.
    """
    if period_basis not in ("quarterly", "annual"):
        raise ValueError(f"period_basis must be 'quarterly' or 'annual', got {period_basis!r}")
    warnings = _Warnings()
    q_inc = _Statement(income, "quarterly income statement")
    q_bs = _Statement(balance_sheet, "quarterly balance sheet")
    q_cf = _Statement(cash_flow, "quarterly cash flow statement")
    a_inc = _Statement(annual_income, "annual income statement")
    a_bs = _Statement(annual_balance_sheet, "annual balance sheet")
    a_cf = _Statement(annual_cash_flow, "annual cash flow statement")

    quarterly_engine = _engine_for(q_inc, q_bs, q_cf, annual_balance=a_bs)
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
                "metrics from it are None.",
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
            f"No {frequency} statement periods are available; every metric is None.",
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
                    "metrics that need it are None.",
                )

    cur_items, qoq_items, yoy_items = (engine.items(p) for _, p in roles)
    for _, period in roles:
        if period is not None:
            warnings.collect(period, engine.items(period))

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
            )
        )

    raw_table = _period_table(quarterly_engine, _table_periods(q_inc, q_cf))
    annual_table: PeriodTable | None = None
    if a_inc.provided or a_cf.provided or a_bs.provided:
        annual_table = _period_table(annual_engine, _table_periods(a_inc, a_cf))

    summary = FinancialSummary(
        period_basis=period_basis,
        current_period=current,
        prior_qoq_period=prior_qoq,
        prior_yoy_period=prior_yoy,
        income=groups["income"],
        cash_flow=groups["cash_flow"],
        capital_allocation=groups["capital_allocation"],
        balance_sheet=groups["balance_sheet"],
        quality_flags=_quality_flags(cur_items, yoy_items, current, prior_yoy),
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
