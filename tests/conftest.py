"""Shared, network-free fixtures. Workstream-specific fixtures live in each test module."""

from __future__ import annotations

from datetime import date

import pytest

from earnings_analyzer.models import FilingRef


def make_filing_ref(
    *,
    ticker: str = "ACME",
    cik: int = 1234567,
    form: str = "10-Q",
    filing_date: date = date(2026, 11, 4),
    period_of_report: date | None = date(2026, 9, 26),
    accession_number: str = "0001234567-26-000191",
    fiscal_period_label: str | None = "Q3 2026",
) -> FilingRef:
    """A valid ``FilingRef`` with a deterministic, resolvable-looking EDGAR index URL."""
    return FilingRef(
        ticker=ticker,
        cik=cik,
        company_name="ACME CORP",
        form=form,
        filing_date=filing_date,
        period_of_report=period_of_report,
        accession_number=accession_number,
        sec_url=FilingRef.build_index_url(cik, accession_number),
        fiscal_period_label=fiscal_period_label,
    )


@pytest.fixture
def filing_ref_factory():
    return make_filing_ref


@pytest.fixture(autouse=True)
def _no_real_edgar_identity(monkeypatch):
    """Unit tests must never depend on the caller's real SEC identity."""
    monkeypatch.delenv("EDGAR_IDENTITY", raising=False)
