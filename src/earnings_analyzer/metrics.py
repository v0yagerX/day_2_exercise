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
"""

from __future__ import annotations

import pandas as pd

from earnings_analyzer.models import FinancialStatements, FinancialSummary, PeriodBasis


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    """``numerator / denominator`` or ``None`` when either is missing or the denominator is 0."""
    raise NotImplementedError


def pct_change(current: float | None, prior: float | None) -> float | None:
    """Relative change in percent, ``(current - prior) / abs(prior) * 100``.

    ``None`` when either value is missing or ``prior == 0``.
    """
    raise NotImplementedError


def bps_change(current_pct: float | None, prior_pct: float | None) -> float | None:
    """Difference of two percentage-point values in basis points (``(cur - prior) * 100``)."""
    raise NotImplementedError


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
    raise NotImplementedError


def summarize_statements(
    statements: FinancialStatements,
    *,
    period_basis: PeriodBasis = "quarterly",
    current_period: str | None = None,
) -> FinancialSummary:
    """Convenience wrapper: convert each ``StatementTable`` to a frame and call
    ``compute_financial_summary``."""
    raise NotImplementedError
