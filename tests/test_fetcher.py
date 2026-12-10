"""Network-free tests for ``earnings_analyzer.fetcher`` (Workstream A).

edgartools objects are replaced by small fakes that mirror the attributes the fetcher reads
in edgartools 6.5: ``EntityFiling.form/filing_date/report_date/accession_no/items/
primary_document``, ``Filing.obj()/xbrl()/attachments/text()``, ``Attachment.document_type/
text()`` and ``Company.get_filings()/income_statement()/balance_sheet()/
cash_flow_statement()``.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from earnings_analyzer import diff_engine, fetcher
from earnings_analyzer.fetcher import (
    EdgarIdentityError,
    FetchError,
    FilingCache,
    FilingCandidate,
    build_earnings_release,
    candidates_from_filings,
    check_quarterly_sums,
    choose_fiscal_period_label,
    choose_press_release_attachment,
    configure_identity,
    derive_fiscal_period_label,
    fetch_analysis_inputs,
    fetch_financial_statements,
    find_latest_transcript,
    find_quarterly_annual_mismatches,
    label_from_dei,
    load_transcript,
    normalize_ticker,
    one_year_earlier,
    parse_items,
    read_env_file,
    select_current_filing,
    select_earnings_release,
    select_prior_sequential,
    select_prior_year,
    statement_table_from_frame,
)
from earnings_analyzer.models import (
    SECTION_MDNA,
    SECTION_RISK_FACTORS,
    FetchResult,
    StatementRow,
    StatementTable,
)
from tests.conftest import make_filing_ref

CIK = 1234567
QUARTERS = ["Q3 2026", "Q2 2026", "Q1 2026", "Q4 2025", "Q3 2025", "Q2 2025", "Q1 2025", "Q4 2024"]
BS_QUARTERS = [
    "Q3 2026",
    "Q2 2026",
    "Q1 2026",
    "Q3 2025",
    "Q2 2025",
    "Q1 2025",
    "Q3 2024",
    "Q2 2024",
]
YEARS = ["FY 2025", "FY 2024", "FY 2023"]

ACC_CURRENT = "0001234567-26-000191"
ACC_PRIOR_SEQ = "0001234567-26-000123"
ACC_PRIOR_YEAR = "0001234567-25-000166"
ACC_EARNINGS_8K = "0001234567-26-000188"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeAttachment:
    def __init__(self, document_type: str, text: Any, *, description: str = "") -> None:
        self.document_type = document_type
        self.description = description
        self.document = f"{document_type.lower()}.htm"
        self._text = text

    def text(self) -> Any:
        if isinstance(self._text, Exception):
            raise self._text
        return self._text


class FakeReport:
    def __init__(self, sections: dict[str, str]) -> None:
        self.sections = sections


class FakeFiling:
    """Mirrors ``edgar.entity.filings.EntityFiling`` attributes used by the fetcher."""

    def __init__(
        self,
        form: str,
        filing_date: date | str,
        accession_no: str,
        report_date: str | None = None,
        *,
        items: str = "",
        primary_document: str | None = None,
        sections: dict[str, str] | None = None,
        attachments: list[FakeAttachment] | None = None,
        body_text: str = "",
        dei: dict[str, Any] | None = None,
        network_log: list[str] | None = None,
        forbid_network: bool = False,
    ) -> None:
        self.form = form
        self.filing_date = filing_date
        self.accession_no = accession_no
        self.report_date = report_date
        self.items = items
        self.primary_document = primary_document or f"acme-{accession_no[-6:]}.htm"
        self.cik = CIK
        self.company = "ACME CORP"
        self._sections = sections
        self._attachments = attachments or []
        self._body_text = body_text
        self._dei = dei
        self.network_log = network_log if network_log is not None else []
        self.forbid_network = forbid_network

    def _hit(self, what: str) -> None:
        self.network_log.append(f"{what}:{self.accession_no}")
        if self.forbid_network:
            raise AssertionError(f"network access to {what} {self.accession_no}")

    def obj(self) -> FakeReport:
        self._hit("obj")
        return FakeReport(
            self._sections
            if self._sections is not None
            else {
                SECTION_RISK_FACTORS: f"Risk factors of {self.accession_no}.",
                SECTION_MDNA: f"MD&A of {self.accession_no}. Revenue grew.",
            }
        )

    def xbrl(self) -> SimpleNamespace:
        self._hit("xbrl")
        if self._dei is None:
            raise ValueError("no XBRL")
        return SimpleNamespace(entity_info=self._dei)

    @property
    def attachments(self) -> list[FakeAttachment]:
        self._hit("attachments")
        return self._attachments

    def text(self) -> str:
        self._hit("text")
        return self._body_text


class FakeFilings:
    """Indexable/sized like ``EntityFilings``."""

    def __init__(self, filings: list[FakeFiling]) -> None:
        self._filings = filings

    def __len__(self) -> int:
        return len(self._filings)

    def __getitem__(self, index: int) -> FakeFiling:
        return self._filings[index]


class FakeCompany:
    """Mirrors ``edgar.Company`` (get_filings form/amendment filtering semantics included)."""

    def __init__(
        self,
        filings: list[FakeFiling],
        statements: dict[tuple[str, str], Any] | None = None,
        *,
        name: str = "ACME CORP",
        forbid_statements: bool = False,
    ) -> None:
        self.cik = CIK
        self.name = name
        self.filings = filings
        self.statements = statements or {}
        self.forbid_statements = forbid_statements
        self.calls: Counter[str] = Counter()
        self.full_loads = 0

    def get_filings(
        self,
        *,
        form: Any = None,
        amendments: bool = True,
        trigger_full_load: bool = True,
        accession_number: str | None = None,
        **_: Any,
    ) -> FakeFilings:
        self.calls["get_filings"] += 1
        if trigger_full_load:
            self.full_loads += 1
        rows = list(self.filings)
        if accession_number:
            return FakeFilings([f for f in rows if f.accession_no == accession_number])
        if form:
            forms = [form] if isinstance(form, str) else list(form)
            if amendments:
                forms = forms + [f"{f}/A" for f in forms]
            rows = [f for f in rows if f.form in forms]
        return FakeFilings(rows)

    def _statement(self, method: str, period: str, periods: int) -> Any:
        self.calls[f"{method}:{period}"] += 1
        if self.forbid_statements:
            raise AssertionError(f"network access to {method}")
        value = self.statements.get((method, period))
        if isinstance(value, Exception):
            raise value
        return value

    def income_statement(self, periods: int = 4, period: str = "annual", **_: Any) -> Any:
        return self._statement("income_statement", period, periods)

    def balance_sheet(self, periods: int = 4, period: str = "annual", **_: Any) -> Any:
        return self._statement("balance_sheet", period, periods)

    def cash_flow_statement(self, periods: int = 4, period: str = "annual", **_: Any) -> Any:
        return self._statement("cash_flow_statement", period, periods)


# ---------------------------------------------------------------------------
# Fixture data (an AMD-like 52/53-week December fiscal year)
# ---------------------------------------------------------------------------


def edgar_frame(rows: list[tuple[str, str | None, dict[str, float]]], periods: list[str]):
    """A frame shaped like ``Company.income_statement(..., as_dataframe=True)``."""
    records = []
    for concept, label, values in rows:
        record: dict[str, Any] = {
            "concept": concept,
            "label": label if label is not None else np.nan,
            "depth": 0,
            "is_abstract": not values,
            "is_total": False,
            "section": np.nan,
            "confidence": 0.95,
        }
        for period in periods:
            record[period] = values.get(period, np.nan)
        records.append(record)
    return pd.DataFrame.from_records(records).set_index("concept")


REVENUE_Q = dict(
    zip(
        QUARTERS,
        [13.377e9, 11.536e9, 10.253e9, 10.27e9, 9.246e9, 7.685e9, 7.438e9, 7.658e9],
        strict=True,
    )
)
OCF_Q = dict(
    zip(QUARTERS, [2.3e9, 2.011e9, 2.159e9, 2.6e9, 2.159e9, 2.011e9, 0.939e9, 1.3e9], strict=True)
)


def income_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    quarterly = edgar_frame(
        [
            ("OperatingExpensesAbstract", "Operating expenses:", {}),
            ("RevenueFromContractWithCustomerExcludingAssessedTax", "Total Revenue", REVENUE_Q),
            ("NetIncomeLoss", None, {q: 0.1 * v for q, v in REVENUE_Q.items()}),
            ("EarningsPerShareDiluted", "Diluted EPS", dict.fromkeys(QUARTERS, 0.44)),
        ],
        QUARTERS,
    )
    fy2025 = sum(REVENUE_Q[q] for q in ["Q1 2025", "Q2 2025", "Q3 2025", "Q4 2025"])
    annual = edgar_frame(
        [
            ("OperatingExpensesAbstract", "Operating expenses:", {}),
            (
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Total Revenue",
                {"FY 2025": fy2025, "FY 2024": 25.785e9, "FY 2023": 22.68e9},
            ),
            ("NetIncomeLoss", "Net Income", {"FY 2025": 0.1 * fy2025, "FY 2024": 1.641e9}),
            ("EarningsPerShareDiluted", "Diluted EPS", {"FY 2025": 2.65, "FY 2024": 1.0}),
        ],
        YEARS,
    )
    return quarterly, annual


def cash_flow_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    end_cash = dict(
        zip(QUARTERS, [6.0e9, 4.4e9, 5.9e9, 5.556e9, 4.8e9, 4.0e9, 3.9e9, 3.8e9], strict=True)
    )
    quarterly = edgar_frame(
        [
            ("NetCashProvidedByUsedInOperatingActivities", "Operating cash flow", OCF_Q),
            ("PaymentsToAcquirePropertyPlantAndEquipment", "Capex", dict.fromkeys(QUARTERS, 2e8)),
            ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash", end_cash),
        ],
        QUARTERS,
    )
    fy2025 = sum(OCF_Q[q] for q in ["Q1 2025", "Q2 2025", "Q3 2025", "Q4 2025"])
    annual = edgar_frame(
        [
            (
                "NetCashProvidedByUsedInOperatingActivities",
                "Operating cash flow",
                {"FY 2025": fy2025},
            ),
            ("PaymentsToAcquirePropertyPlantAndEquipment", "Capex", {"FY 2025": 8e8}),
            (
                "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
                "Cash",
                {"FY 2025": 5.556e9},
            ),
        ],
        YEARS,
    )
    return quarterly, annual


def balance_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    quarterly = edgar_frame(
        [("AccountsReceivableNetCurrent", "Receivables", dict.fromkeys(BS_QUARTERS, 6.2e9))],
        BS_QUARTERS,
    )
    annual = edgar_frame(
        [("AccountsReceivableNetCurrent", "Receivables", dict.fromkeys(YEARS, 6.0e9))], YEARS
    )
    return quarterly, annual


def standard_statements() -> dict[tuple[str, str], Any]:
    iq, ia = income_frames()
    cq, ca = cash_flow_frames()
    bq, ba = balance_frames()
    return {
        ("income_statement", "quarterly"): iq,
        ("income_statement", "annual"): ia,
        ("cash_flow_statement", "quarterly"): cq,
        ("cash_flow_statement", "annual"): ca,
        ("balance_sheet", "quarterly"): bq,
        ("balance_sheet", "annual"): ba,
    }


PRESS_RELEASE = "ACME Reports Third Quarter 2026 Financial Results. Revenue was $13.4 billion."
CURRENT_DEI = {
    "fiscal_period": "Q3",
    "fiscal_year": "2026",
    "fiscal_year_end_month": 12,
    "fiscal_year_end_day": 26,
}


def standard_filings(
    network_log: list[str] | None = None, *, forbid_network: bool = False
) -> list[FakeFiling]:
    def filing(*args: Any, **kwargs: Any) -> FakeFiling:
        return FakeFiling(*args, network_log=network_log, forbid_network=forbid_network, **kwargs)

    return [
        filing("8-K", date(2026, 12, 8), "0001234567-26-000223", "2026-12-02", items="5.02"),
        filing("10-Q", date(2026, 11, 4), ACC_CURRENT, "2026-09-26", dei=CURRENT_DEI),
        filing(
            "8-K",
            date(2026, 11, 3),
            ACC_EARNINGS_8K,
            "2026-11-03",
            items="2.02,7.01,9.01",
            attachments=[
                FakeAttachment("8-K", "Item 2.02 Results of Operations"),
                FakeAttachment("EX-99.1", PRESS_RELEASE),
                FakeAttachment("EX-99.2", "Earnings slides"),
                FakeAttachment("GRAPHIC", None),
            ],
        ),
        filing("8-K", date(2026, 8, 4), "0001234567-26-000121", "2026-08-04", items="2.02,9.01"),
        filing("10-Q", date(2026, 8, 5), ACC_PRIOR_SEQ, "2026-06-27"),
        filing("10-Q", date(2026, 5, 6), "0001234567-26-000076", "2026-03-28"),
        filing("10-K", date(2026, 2, 4), "0001234567-26-000018", "2025-12-27"),
        filing("10-K/A", date(2026, 2, 4), "0001234567-26-000021", "2025-12-27"),
        filing("10-Q", date(2025, 11, 5), ACC_PRIOR_YEAR, "2025-09-27"),
        filing("10-Q", date(2025, 8, 6), "0001234567-25-000108", "2025-06-28"),
        filing("10-K", date(2025, 2, 5), "0001234567-25-000012", "2024-12-28"),
    ]


def cand(
    form: str,
    filing_date: date,
    accession: str,
    period: date | None = None,
    items: tuple[str, ...] = (),
) -> FilingCandidate:
    return FilingCandidate(
        form=form,
        filing_date=filing_date,
        accession_number=accession,
        period_of_report=period,
        items=items,
    )


def standard_candidates() -> list[FilingCandidate]:
    return candidates_from_filings(FakeFilings(standard_filings()))


@pytest.fixture(autouse=True)
def _fake_section_extractor(monkeypatch):
    """diff_engine is developed in parallel: never depend on its real implementation."""

    def extract(report: Any, form: str) -> dict[str, str]:
        assert form in {"10-Q", "10-K", "10-Q/A", "10-K/A"}
        return dict(report.sections)

    monkeypatch.setattr(diff_engine, "extract_sections", extract)


@pytest.fixture
def registered(monkeypatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(fetcher, "_register_identity", calls.append)
    edgar_logger = logging.getLogger("edgar")
    level = edgar_logger.level
    edgar_logger.setLevel(logging.NOTSET)
    yield calls
    edgar_logger.setLevel(level)


def run_fetch(company: FakeCompany, tmp_path: Path, **kwargs: Any) -> FetchResult:
    kwargs.setdefault("cache_dir", tmp_path / "cache")
    kwargs.setdefault("transcripts_dir", tmp_path / "transcripts")
    return fetch_analysis_inputs("acme", company_factory=lambda _ticker: company, **kwargs)


def codes(result: FetchResult) -> list[str]:
    return [w.code for w in result.warnings]


def assert_no_nan(table: StatementTable | None) -> None:
    assert table is not None
    for row in table.rows:
        for value in row.values.values():
            assert value is None or math.isfinite(value)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def test_identity_argument_wins_over_environment(monkeypatch, registered):
    monkeypatch.setenv("EDGAR_IDENTITY", "Env User env@example.com")
    assert configure_identity("Arg User arg@example.com") == "Arg User arg@example.com"
    assert registered == ["Arg User arg@example.com"]


def test_identity_from_environment(monkeypatch, tmp_path, registered):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EDGAR_IDENTITY", "  Env User env@example.com  ")
    assert configure_identity() == "Env User env@example.com"
    assert registered == ["Env User env@example.com"]
    assert logging.getLogger("edgar").level >= logging.ERROR


def test_identity_from_dotenv_in_cwd(monkeypatch, tmp_path, registered):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# comment\nOTHER=1\nexport EDGAR_IDENTITY='Dot Env dotenv@example.com'\n",
        encoding="utf-8",
    )
    assert configure_identity() == "Dot Env dotenv@example.com"
    assert registered == ["Dot Env dotenv@example.com"]


def test_identity_environment_not_overridden_by_dotenv(monkeypatch, tmp_path, registered):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text('EDGAR_IDENTITY="File file@example.com"\n', encoding="utf-8")
    monkeypatch.setenv("EDGAR_IDENTITY", "Env env@example.com")
    assert configure_identity() == "Env env@example.com"
    assert os.environ["EDGAR_IDENTITY"] == "Env env@example.com"


def test_identity_unset_raises_actionable_error(monkeypatch, tmp_path, registered):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(EdgarIdentityError) as info:
        configure_identity()
    message = str(info.value)
    assert "not set" in message
    assert 'export EDGAR_IDENTITY="Your Name your.email@example.com"' in message
    assert ".env.example" in message
    assert "SEC" in message and "\n" in message
    assert registered == []


@pytest.mark.parametrize("value", ["", "   ", '""'])
def test_identity_blank_raises(monkeypatch, tmp_path, registered, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EDGAR_IDENTITY", value)
    with pytest.raises(EdgarIdentityError, match="blank"):
        configure_identity()
    assert registered == []


@pytest.mark.parametrize("value", ["Jane Analyst", "jane at example dot com", "a@b"])
def test_identity_without_email_raises(monkeypatch, tmp_path, registered, value):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(EdgarIdentityError, match="email"):
        configure_identity(value)
    assert registered == []


def test_identity_blank_dotenv_value_raises(monkeypatch, tmp_path, registered):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("EDGAR_IDENTITY=\n", encoding="utf-8")
    with pytest.raises(EdgarIdentityError, match="blank"):
        configure_identity()


def test_read_env_file_variants(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "\n".join(
            [
                "# full-line comment",
                "PLAIN=value  # trailing comment",
                'DOUBLE="quoted # not a comment"',
                "SINGLE='single'",
                "export EXPORTED=yes",
                "not a pair",
                "1BAD=x",
                "  SPACED  =  spaced value  ",
            ]
        ),
        encoding="utf-8",
    )
    assert read_env_file(env) == {
        "PLAIN": "value",
        "DOUBLE": "quoted # not a comment",
        "SINGLE": "single",
        "EXPORTED": "yes",
        "SPACED": "spaced value",
    }
    assert read_env_file(tmp_path / "missing.env") == {}


def test_fetch_without_identity_fails_before_network(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def boom(_ticker: str) -> Any:
        raise AssertionError("must not reach edgartools")

    monkeypatch.setattr(fetcher, "_edgar_company", boom)
    with pytest.raises(EdgarIdentityError):
        fetch_analysis_inputs("AMD", cache_dir=tmp_path / "c", transcripts_dir=tmp_path / "t")


# ---------------------------------------------------------------------------
# Candidates and filing selection
# ---------------------------------------------------------------------------


def test_candidates_from_filings_parses_submissions_metadata():
    filings = FakeFilings(
        [
            FakeFiling("10-q", "2026-11-04", ACC_CURRENT, "2026-09-26", primary_document="a.htm"),
            FakeFiling("8-K", date(2026, 11, 3), ACC_EARNINGS_8K, "", items="2.02,7.01,9.01"),
        ]
    )
    current, release = candidates_from_filings(filings)
    assert current.form == "10-Q"
    assert current.filing_date == date(2026, 11, 4)
    assert current.period_of_report == date(2026, 9, 26)
    assert current.primary_document == "a.htm"
    assert current.cik == CIK
    assert release.period_of_report is None
    assert release.items == ("2.02", "7.01", "9.01")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2.02,7.01,9.01", ("2.02", "7.01", "9.01")),
        (["Item 2.02", "Item 9.01", "Item 2.02"], ("2.02", "9.01")),
        ("", ()),
        (None, ()),
    ],
)
def test_parse_items(raw, expected):
    assert parse_items(raw) == expected


def test_current_filing_excludes_amendments_by_default():
    candidates = [
        cand("10-Q", date(2026, 11, 4), ACC_CURRENT, date(2026, 9, 26)),
        cand("10-Q/A", date(2026, 11, 20), "0001234567-26-000199", date(2026, 9, 26)),
    ]
    assert select_current_filing(candidates).accession_number == ACC_CURRENT
    amended = select_current_filing(candidates, include_amendments=True)
    assert amended.form == "10-Q/A"


def test_current_filing_form_choice():
    candidates = standard_candidates()
    assert select_current_filing(candidates, "auto").accession_number == ACC_CURRENT
    assert select_current_filing(candidates, "10-Q").accession_number == ACC_CURRENT
    tenk = select_current_filing(candidates, "10-K")
    assert (tenk.form, tenk.accession_number) == ("10-K", "0001234567-26-000018")
    tenk_a = select_current_filing(candidates, "10-K", include_amendments=True)
    assert tenk_a.form == "10-K/A"  # same filing date, later accession
    assert select_current_filing([], "auto") is None
    with pytest.raises(ValueError):
        select_current_filing(candidates, "8-K")  # type: ignore[arg-type]


def test_prior_sequential_for_10k_is_previous_10k_and_prefers_original():
    candidates = standard_candidates()
    current = select_current_filing(candidates, "10-K", include_amendments=True)
    assert current.form == "10-K/A"
    prior = select_prior_sequential(candidates, current, include_amendments=True)
    # The original 10-K for the same period is not "earlier"; the FY2024 10-K is.
    assert prior.accession_number == "0001234567-25-000012"

    original = select_current_filing(candidates, "10-K")
    assert select_prior_sequential(candidates, original).period_of_report == date(2024, 12, 28)


def test_prior_sequential_prefers_original_over_amendment_for_same_period():
    current = cand("10-K", date(2027, 2, 3), "0001234567-27-000010", date(2026, 12, 26))
    candidates = [
        current,
        cand("10-K", date(2026, 2, 4), "0001234567-26-000018", date(2025, 12, 27)),
        cand("10-K/A", date(2026, 4, 30), "0001234567-26-000080", date(2025, 12, 27)),
    ]
    prior = select_prior_sequential(candidates, current, include_amendments=True)
    assert prior.accession_number == "0001234567-26-000018"


def test_prior_sequential_for_10q_skips_10k():
    candidates = standard_candidates()
    q1 = next(c for c in candidates if c.accession_number == "0001234567-26-000076")
    prior = select_prior_sequential(candidates, q1)
    assert prior.form == "10-Q"
    assert prior.period_of_report == date(2025, 9, 27)  # Q3 of the prior fiscal year

    current = select_current_filing(candidates)
    assert select_prior_sequential(candidates, current).accession_number == ACC_PRIOR_SEQ


def test_prior_sequential_without_period_uses_filing_date():
    current = cand("10-Q", date(2026, 11, 4), ACC_CURRENT, None)
    older = cand("10-Q", date(2026, 8, 5), ACC_PRIOR_SEQ, None)
    assert select_prior_sequential([current, older], current) == older
    assert select_prior_sequential([current], current) is None


@pytest.mark.parametrize(
    ("current_period", "prior_period"),
    [
        (date(2026, 9, 26), date(2025, 9, 27)),  # AMD-style 52/53-week calendar
        (date(2026, 10, 25), date(2025, 10, 26)),  # NVDA-style
        (date(2027, 1, 2), date(2025, 12, 27)),  # 53rd week pushes the quarter into January
        (date(2026, 9, 30), date(2025, 9, 30)),  # calendar quarters
    ],
)
def test_prior_year_tolerates_52_53_week_calendars(current_period, prior_period):
    current = cand("10-Q", date(2026, 11, 4), ACC_CURRENT, current_period)
    expected = cand("10-Q", date(2025, 11, 5), ACC_PRIOR_YEAR, prior_period)
    sequential = cand("10-Q", date(2026, 8, 5), ACC_PRIOR_SEQ, current_period - timedelta(days=91))
    assert select_prior_year([current, expected, sequential], current) == expected


def test_prior_year_window_and_missing():
    current = cand("10-Q", date(2026, 11, 4), ACC_CURRENT, date(2026, 9, 26))
    too_far = cand("10-Q", date(2025, 11, 5), ACC_PRIOR_YEAR, date(2025, 9, 5))  # 21 days off
    amended = cand("10-Q/A", date(2025, 12, 1), "0001234567-25-000200", date(2025, 9, 27))
    assert select_prior_year([current, too_far], current) is None
    assert select_prior_year([current, amended], current) is None
    assert select_prior_year([current, amended], current, include_amendments=True) == amended
    assert select_prior_year([current], cand("10-Q", date(2026, 1, 1), "x", None)) is None


def test_one_year_earlier_handles_leap_day():
    assert one_year_earlier(date(2024, 2, 29)) == date(2023, 2, 28)
    assert one_year_earlier(date(2026, 9, 26)) == date(2025, 9, 26)


# ---------------------------------------------------------------------------
# Earnings-release 8-K selection
# ---------------------------------------------------------------------------


def test_earnings_release_picks_item_202_within_window():
    candidates = standard_candidates()
    current = select_current_filing(candidates)
    release = select_earnings_release(candidates, current)
    assert release.accession_number == ACC_EARNINGS_8K


def test_earnings_release_window_edges():
    current = cand("10-Q", date(2026, 11, 4), ACC_CURRENT, date(2026, 9, 26))
    before_period = cand("8-K", date(2026, 9, 20), "0001234567-26-000150", items=("2.02",))
    too_late = cand("8-K", date(2026, 11, 15), "0001234567-26-000210", items=("2.02",))
    after = cand("8-K", date(2026, 11, 10), "0001234567-26-000200", items=("2.02", "9.01"))
    later_after = cand("8-K", date(2026, 11, 12), "0001234567-26-000205", items=("2.02",))
    other_item = cand("8-K", date(2026, 11, 3), "0001234567-26-000188", items=("5.02",))
    amended = cand("8-K/A", date(2026, 11, 3), "0001234567-26-000189", items=("2.02",))
    pool = [current, before_period, too_late, after, later_after, other_item, amended]
    # Nothing on/before the 10-Q: the earliest one after it (within 10 days) wins.
    assert select_earnings_release(pool, current) == after
    assert select_earnings_release(pool, current, include_amendments=True) == amended
    on_day = cand("8-K", date(2026, 11, 4), "0001234567-26-000190", items=("2.02",))
    assert select_earnings_release([*pool, on_day], current) == on_day
    assert select_earnings_release([current, before_period, too_late, other_item], current) is None


def test_earnings_release_window_without_period_of_report():
    current = cand("10-K", date(2026, 2, 4), "0001234567-26-000018", None)
    release = cand("8-K", date(2026, 1, 28), ACC_EARNINGS_8K, items=("2.02",))
    stale = cand("8-K", date(2025, 10, 1), "0001234567-25-000150", items=("2.02",))
    assert select_earnings_release([current, release, stale], current) == release


# ---------------------------------------------------------------------------
# Fiscal-period labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("form", "period", "fye_month", "expected"),
    [
        ("10-Q", date(2026, 9, 26), 12, "Q3 2026"),  # AMD
        ("10-Q", date(2026, 3, 28), 12, "Q1 2026"),
        ("10-K", date(2025, 12, 27), 12, "FY 2025"),
        ("10-Q", date(2026, 10, 25), 1, "Q3 2027"),  # NVDA: FY ends late January
        ("10-Q", date(2025, 12, 27), 9, "Q1 2026"),  # AAPL: FY ends September
        ("10-K", date(2023, 1, 1), 12, "FY 2022"),  # 52/53-week year ending Jan 1
        ("10-Q/A", date(2026, 6, 27), 12, "Q2 2026"),
        ("10-Q", date(2026, 12, 26), 12, None),  # a "Q4" 10-Q is not a standard quarter
        ("10-Q", date(2026, 9, 26), None, None),
        ("10-Q", None, 12, None),
    ],
)
def test_derive_fiscal_period_label(form, period, fye_month, expected):
    assert derive_fiscal_period_label(form, period, fye_month) == expected


def test_label_from_dei():
    assert label_from_dei("10-Q", "Q3", "2026") == "Q3 2026"
    assert label_from_dei("10-K", "FY", 2025) == "FY 2025"
    assert label_from_dei("10-Q", "FY", "2026") is None
    assert label_from_dei("10-K", "Q4", "2025") is None
    assert label_from_dei("10-Q", "Q3", "26") is None
    assert label_from_dei("10-Q", None, "2026") is None


def test_choose_fiscal_period_label():
    label, warnings = choose_fiscal_period_label(
        "10-Q", dei_label="Q3 2026", date_label="Q3 2026", available=QUARTERS
    )
    assert (label, warnings) == ("Q3 2026", [])

    label, warnings = choose_fiscal_period_label(
        "10-Q", dei_label="Q3 2025", date_label="Q3 2026", available=QUARTERS
    )
    assert label == "Q3 2026"  # quarterly: the date-derived label wins
    assert [w.code for w in warnings] == ["fiscal_period_label_conflict"]

    label, warnings = choose_fiscal_period_label(
        "10-K", dei_label="FY 2025", date_label="FY 2026", available=YEARS
    )
    assert label == "FY 2025"

    label, warnings = choose_fiscal_period_label(
        "10-Q", dei_label=None, date_label="Q4 2026", available=QUARTERS
    )
    assert label is None
    assert [w.code for w in warnings] == ["fiscal_period_label_unverified"]
    assert "newest column 'Q3 2026'" in warnings[0].message

    label, warnings = choose_fiscal_period_label(
        "10-Q", dei_label="Q3 2026", date_label=None, available=[]
    )
    assert label is None
    assert "no statement columns" in warnings[0].message


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------


def test_fetch_financial_statements_nan_free_and_labelled():
    company = FakeCompany([], standard_statements())
    statements, warnings = fetch_financial_statements(company, quarters=8, years=3)
    assert warnings == []
    assert statements.income_quarterly.periods == QUARTERS
    assert statements.balance_sheet_quarterly.periods == BS_QUARTERS
    assert statements.income_annual.periods == YEARS
    for attr in (
        "income_quarterly",
        "balance_sheet_quarterly",
        "cash_flow_quarterly",
        "income_annual",
        "balance_sheet_annual",
        "cash_flow_annual",
    ):
        assert_no_nan(getattr(statements, attr))
    rows = {row.concept: row for row in statements.income_quarterly.rows}
    assert rows["NetIncomeLoss"].label == "NetIncomeLoss"  # NaN label -> concept
    assert rows["OperatingExpensesAbstract"].values == dict.fromkeys(QUARTERS)
    assert rows["RevenueFromContractWithCustomerExcludingAssessedTax"].values["Q3 2026"] == 13.377e9
    assert "NaN" not in statements.model_dump_json()
    # Round trip back into the canonical statement frame used by metrics.
    frame = statements.income_quarterly.to_dataframe()
    assert list(frame.columns) == ["label", *QUARTERS]


def test_fetch_financial_statements_failures_become_warnings():
    statements = standard_statements()
    statements[("balance_sheet", "quarterly")] = RuntimeError("facts unavailable")
    statements[("cash_flow_statement", "annual")] = None
    statements[("income_statement", "annual")] = edgar_frame([("X", "x", {})], [])
    company = FakeCompany([], statements)
    result, warnings = fetch_financial_statements(company)
    assert result.balance_sheet_quarterly is None
    assert result.cash_flow_annual is None
    assert result.income_annual is None
    assert result.income_quarterly is not None
    assert [w.code for w in warnings] == [
        "statement_fetch_failed",
        "statement_empty",
        "statement_unavailable",
    ]
    assert "facts unavailable" in warnings[0].message


def test_statement_table_from_frame_drops_duplicate_period_columns():
    frame = edgar_frame([("Revenues", "Revenue", {"Q3 2026": 1.0, "Q2 2026": 2.0})], QUARTERS[:2])
    duplicated = pd.concat([frame, frame[["Q2 2026"]]], axis=1)
    table, warnings = statement_table_from_frame(
        duplicated, statement="income", frequency="quarterly"
    )
    assert table.periods == ["Q3 2026", "Q2 2026"]
    assert [w.code for w in warnings] == ["statement_duplicate_columns"]


def _table(
    statement: str, frequency: str, periods: list[str], rows: dict[str, list]
) -> StatementTable:
    return StatementTable(
        statement=statement,  # type: ignore[arg-type]
        frequency=frequency,  # type: ignore[arg-type]
        periods=periods,
        rows=[
            StatementRow(
                concept=c.split("#")[0], label=c, values=dict(zip(periods, v, strict=True))
            )
            for c, v in rows.items()
        ],
    )


def test_quarterly_sum_check_detects_ytd_leak_and_skips_instants():
    q_periods = ["Q4 2025", "Q3 2025", "Q2 2025", "Q1 2025"]
    quarterly = _table(
        "cash_flow",
        "quarterly",
        q_periods,
        {
            "NetCashProvidedByUsedInOperatingActivities": [2600.0, 2159.0, 2011.0, 939.0],
            # Q3 is a 9-month YTD figure (edgartools fallback); Q4 derived as FY - 9M.
            "InventoryWriteDown": [0.0, 800.0, 800.0, 0.0],
            "CashCashEquivalentsAtCarryingValue": [5556.0, 4800.0, 4000.0, 3900.0],
            "EarningsPerShareDiluted": [0.92, 0.75, 0.54, 0.44],
            "ShareBasedCompensation": [486.0, 419.0, None, 364.0],
        },
    )
    annual = _table(
        "cash_flow",
        "annual",
        ["FY 2025", "FY 2024"],
        {
            "NetCashProvidedByUsedInOperatingActivities": [7709.0, 3041.0],
            "InventoryWriteDown": [800.0, 0.0],
            "CashCashEquivalentsAtCarryingValue": [5556.0, 3787.0],
            "EarningsPerShareDiluted": [2.65, 1.0],
            "ShareBasedCompensation": [1638.0, 1407.0],
        },
    )
    assert find_quarterly_annual_mismatches(quarterly, annual) == [
        ("InventoryWriteDown", "FY 2025", 1600.0, 800.0)
    ]
    (warning,) = check_quarterly_sums(quarterly, annual)
    assert warning.code == "quarterly_annual_mismatch"
    assert "InventoryWriteDown FY 2025" in warning.message
    assert "year-to-date" in warning.message


def test_quarterly_sum_check_matches_any_duplicate_annual_row():
    periods = ["Q4 2025", "Q3 2025", "Q2 2025", "Q1 2025"]
    quarterly = _table("cash_flow", "quarterly", periods, {"CashIncrease": [1.0, 2.0, 3.0, 4.0]})
    annual = _table(
        "cash_flow",
        "annual",
        ["FY 2025"],
        {"CashIncrease#balance": [99.0], "CashIncrease#delta": [10.0]},
    )
    assert find_quarterly_annual_mismatches(quarterly, annual) == []
    incomplete = _table("cash_flow", "quarterly", periods[:3], {"CashIncrease": [1.0, 2.0, 3.0]})
    assert find_quarterly_annual_mismatches(incomplete, annual) == []


# ---------------------------------------------------------------------------
# Earnings release text
# ---------------------------------------------------------------------------


def test_choose_press_release_attachment_priority():
    ex99 = FakeAttachment("EX-99", "generic")
    ex9901 = FakeAttachment("EX-99.01", "zero-one")
    ex991 = FakeAttachment("ex-99.1", "primary")
    described = FakeAttachment("EX-99.3", "described", description="PRESS RELEASE DATED ...")
    assert choose_press_release_attachment([ex99, ex9901, ex991]) is ex991
    assert choose_press_release_attachment([ex99, ex9901]) is ex9901
    assert choose_press_release_attachment([FakeAttachment("8-K", ""), ex99]) is ex99
    assert choose_press_release_attachment([FakeAttachment("EX-99.2", "x"), described]) is described
    assert choose_press_release_attachment([FakeAttachment("EX-10.1", "contract")]) is None


def _eightk_ref():
    return make_filing_ref(
        form="8-K",
        filing_date=date(2026, 11, 3),
        period_of_report=date(2026, 11, 3),
        accession_number=ACC_EARNINGS_8K,
        fiscal_period_label=None,
    )


def test_build_earnings_release_truncates_long_exhibit():
    filing = FakeFiling(
        "8-K",
        date(2026, 11, 3),
        ACC_EARNINGS_8K,
        attachments=[FakeAttachment("EX-99.1", "x" * 70_000)],
    )
    release, warnings = build_earnings_release(filing, _eightk_ref(), ["2.02", "9.01"])
    assert release.exhibit == "EX-99.1"
    assert len(release.text) == 60_000
    assert release.truncated is True
    assert release.items == ["2.02", "9.01"]
    assert [w.code for w in warnings] == ["earnings_release_truncated"]


def test_build_earnings_release_falls_back_to_8k_body():
    filing = FakeFiling(
        "8-K",
        date(2026, 11, 3),
        ACC_EARNINGS_8K,
        attachments=[FakeAttachment("EX-99.1", RuntimeError("download failed"))],
        body_text="  Item 2.02 Results of Operations and Financial Condition.  ",
    )
    release, warnings = build_earnings_release(filing, _eightk_ref(), ["2.02"])
    assert release.exhibit is None
    assert release.text == "Item 2.02 Results of Operations and Financial Condition."
    assert release.truncated is False
    assert [w.code for w in warnings] == [
        "earnings_release_exhibit_failed",
        "earnings_release_exhibit_missing",
    ]


def test_build_earnings_release_without_any_text():
    filing = FakeFiling("8-K", date(2026, 11, 3), ACC_EARNINGS_8K, body_text="   ")
    release, warnings = build_earnings_release(filing, _eightk_ref(), ["2.02"])
    assert release is None
    assert warnings[-1].code == "earnings_release_text_unavailable"


# ---------------------------------------------------------------------------
# Transcripts
# ---------------------------------------------------------------------------


def _write(path: Path, text: str | bytes, mtime: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


def test_transcript_newest_by_mtime(tmp_path):
    base = tmp_path / "transcripts" / "ACME"
    _write(base / "2026-Q2-call.md", "old call", 1_700_000_000)
    newest = _write(base / "2026-Q3-call.txt", "Operator: welcome to the Q3 call", 1_800_000_000)
    _write(base / "notes.pdf", "ignored suffix", 1_900_000_000)
    _write(base / ".hidden.txt", "ignored hidden", 1_900_000_000)
    _write(base / "empty.md", "", 1_900_000_000)
    transcript = load_transcript("acme", transcripts_dir=tmp_path / "transcripts")
    assert transcript.path == str(newest)
    assert transcript.source == "auto_discovered"
    assert transcript.text == "Operator: welcome to the Q3 call"
    assert transcript.truncated is False


def test_transcript_none_when_missing(tmp_path):
    assert load_transcript("ACME", transcripts_dir=tmp_path / "nope") is None
    (tmp_path / "t" / "ACME").mkdir(parents=True)
    assert load_transcript("ACME", transcripts_dir=tmp_path / "t") is None


def test_transcript_case_insensitive_ticker_directory(tmp_path):
    path = _write(tmp_path / "t" / "acme" / "call.md", "lower-case folder", 1_800_000_000)
    assert find_latest_transcript(tmp_path / "t", "ACME") == path


def test_transcript_explicit_path_wins(tmp_path):
    _write(tmp_path / "t" / "ACME" / "newer.txt", "auto", 1_900_000_000)
    explicit = _write(tmp_path / "elsewhere.md", "explicit transcript", 1_000_000_000)
    transcript = load_transcript("ACME", transcripts_dir=tmp_path / "t", explicit_path=explicit)
    assert (transcript.path, transcript.source) == (str(explicit), "explicit")


def test_transcript_explicit_missing_or_empty_raises(tmp_path):
    with pytest.raises(FetchError, match="not found"):
        load_transcript("ACME", explicit_path=tmp_path / "missing.txt")
    empty = _write(tmp_path / "empty.txt", "  \n", 1_000_000_000)
    with pytest.raises(FetchError, match="empty"):
        load_transcript("ACME", explicit_path=empty)


def test_transcript_truncation_and_utf8_replacement(tmp_path):
    raw = b"\xef\xbb\xbfCEO: margins \xff improved. " + b"y" * 130_000
    path = _write(tmp_path / "t" / "ACME" / "call.txt", raw, 1_800_000_000)
    transcript = load_transcript("ACME", transcripts_dir=tmp_path / "t")
    assert transcript.path == str(path)
    assert transcript.truncated is True
    assert len(transcript.text) == 120_000
    assert transcript.text.startswith("CEO: margins � improved.")


# ---------------------------------------------------------------------------
# End-to-end orchestration with the cache
# ---------------------------------------------------------------------------


def test_fetch_end_to_end_with_fakes(tmp_path):
    log: list[str] = []
    company = FakeCompany(standard_filings(log), standard_statements())
    _write(tmp_path / "transcripts" / "ACME" / "q3.md", "Call transcript", 1_800_000_000)
    result = run_fetch(company, tmp_path)

    assert (result.ticker, result.cik, result.company_name, result.form) == (
        "ACME",
        CIK,
        "ACME CORP",
        "10-Q",
    )
    current = result.current.filing
    assert current.accession_number == ACC_CURRENT
    assert current.fiscal_period_label == "Q3 2026"
    assert current.period_of_report == date(2026, 9, 26)
    assert current.sec_url == (
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000191/"
        "0001234567-26-000191-index.html"
    )
    assert current.primary_document_url == (
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000191/acme-000191.htm"
    )
    assert result.current.sections[SECTION_MDNA].startswith("MD&A of 0001234567-26-000191")
    assert result.prior_sequential.filing.accession_number == ACC_PRIOR_SEQ
    assert result.prior_sequential.filing.fiscal_period_label == "Q2 2026"
    assert result.prior_year.filing.accession_number == ACC_PRIOR_YEAR
    assert result.prior_year.filing.fiscal_period_label == "Q3 2025"
    release = result.earnings_release
    assert release.filing.accession_number == ACC_EARNINGS_8K
    assert (release.exhibit, release.text, release.items) == (
        "EX-99.1",
        PRESS_RELEASE,
        ["2.02", "7.01", "9.01"],
    )
    assert result.transcript.text == "Call transcript"
    assert result.from_cache is False
    assert codes(result) == []
    assert company.full_loads == 0  # comparables were found in the recent filings page
    assert "NaN" not in result.model_dump_json()

    cache_files = sorted(p.name for p in (tmp_path / "cache" / "ACME").iterdir())
    assert cache_files == sorted(
        f"{a}.json" for a in (ACC_CURRENT, ACC_PRIOR_SEQ, ACC_PRIOR_YEAR, ACC_EARNINGS_8K)
    )
    stored = json.loads((tmp_path / "cache" / "ACME" / f"{ACC_CURRENT}.json").read_text())
    assert stored["cache_version"] == fetcher.CACHE_VERSION
    assert stored["analysis"]["fiscal_period_label"] == "Q3 2026"
    assert stored["analysis"]["prior_sequential_accession"] == ACC_PRIOR_SEQ
    assert stored["analysis"]["prior_year_accession"] == ACC_PRIOR_YEAR
    assert stored["analysis"]["earnings_release_accession"] == ACC_EARNINGS_8K
    prior_file = json.loads((tmp_path / "cache" / "ACME" / f"{ACC_PRIOR_SEQ}.json").read_text())
    assert prior_file["analysis"] is None
    assert not list((tmp_path / "cache" / "ACME").glob("*.tmp"))


def test_second_run_is_served_from_cache(tmp_path):
    first = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)

    log: list[str] = []
    offline = FakeCompany(standard_filings(log, forbid_network=True), forbid_statements=True)
    second = run_fetch(offline, tmp_path)

    assert log == []  # no filing documents, XBRL or exhibits were touched
    assert sum(v for k, v in offline.calls.items() if k != "get_filings") == 0
    assert second.from_cache is True
    assert second.fetched_at == first.fetched_at
    assert second.model_dump(exclude={"from_cache", "transcript"}) == first.model_dump(
        exclude={"from_cache", "transcript"}
    )


def test_refresh_bypasses_cache_reads_and_rewrites(tmp_path):
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    company = FakeCompany(standard_filings(), standard_statements())
    result = run_fetch(company, tmp_path, refresh=True)
    assert result.from_cache is False
    assert company.calls["income_statement:quarterly"] == 1
    again = run_fetch(
        FakeCompany(standard_filings(forbid_network=True), forbid_statements=True), tmp_path
    )
    assert again.from_cache is True


def test_corrupt_cache_file_is_ignored_and_refetched(tmp_path):
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    current_file = tmp_path / "cache" / "ACME" / f"{ACC_CURRENT}.json"
    current_file.write_text("{ this is not json", encoding="utf-8")
    prior_file = tmp_path / "cache" / "ACME" / f"{ACC_PRIOR_SEQ}.json"
    prior_file.write_text(json.dumps({"format": fetcher.CACHE_FORMAT}), encoding="utf-8")

    company = FakeCompany(standard_filings(), standard_statements())
    result = run_fetch(company, tmp_path)
    assert result.from_cache is False
    assert codes(result).count("cache_corrupt") == 1
    assert codes(result).count("cache_version_mismatch") == 1
    assert company.calls["income_statement:quarterly"] == 1
    assert result.current.filing.fiscal_period_label == "Q3 2026"
    # Both files were rewritten with valid content: the next run is fully cached again.
    third = run_fetch(
        FakeCompany(standard_filings(forbid_network=True), forbid_statements=True), tmp_path
    )
    assert third.from_cache is True
    assert "cache_corrupt" not in codes(third)


def test_cache_entry_for_wrong_accession_is_rejected(tmp_path):
    cache = FilingCache(tmp_path)
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    source = tmp_path / "cache" / "ACME" / f"{ACC_PRIOR_SEQ}.json"
    (tmp_path / f"{ACC_PRIOR_YEAR}.json").write_text(source.read_text(), encoding="utf-8")
    warnings: list = []
    assert cache.load(ACC_PRIOR_YEAR, "filing_sections", warnings) is None
    assert [w.code for w in warnings] == ["cache_corrupt"]
    assert cache.load(ACC_PRIOR_YEAR, "earnings_release", []) is None
    assert (
        FilingCache(tmp_path, read_enabled=False).load(ACC_PRIOR_YEAR, "filing_sections", [])
        is None
    )


def test_changed_parameters_invalidate_cached_analysis(tmp_path):
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    company = FakeCompany(standard_filings(), standard_statements())
    result = run_fetch(company, tmp_path, quarters=4)
    assert result.from_cache is False
    assert company.calls["income_statement:quarterly"] == 1


def test_section_extraction_failure_is_warned_and_not_cached(tmp_path, monkeypatch):
    def broken(report: Any, form: str) -> dict[str, str]:
        raise NotImplementedError

    monkeypatch.setattr(diff_engine, "extract_sections", broken)
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.current.sections == {}
    assert codes(result).count("section_extraction_failed") == 3
    assert "NotImplementedError" in result.warnings[0].message
    cache_dir = tmp_path / "cache" / "ACME"
    assert not (cache_dir / f"{ACC_PRIOR_SEQ}.json").exists()
    stored = json.loads((cache_dir / f"{ACC_CURRENT}.json").read_text())
    assert stored["sections_complete"] is False
    assert stored["analysis"] is not None

    # Once extraction works, the next run re-extracts but reuses the statements snapshot.
    monkeypatch.setattr(diff_engine, "extract_sections", lambda report, form: report.sections)
    company = FakeCompany(standard_filings(), forbid_statements=True)
    rerun = run_fetch(company, tmp_path)
    assert rerun.from_cache is False
    assert SECTION_MDNA in rerun.current.sections
    assert "section_extraction_failed" not in codes(rerun)
    assert rerun.statements == result.statements


def test_empty_sections_and_parse_failures_are_warned(tmp_path):
    filings = standard_filings()
    filings[1]._sections = {SECTION_MDNA: "   "}

    def broken_obj() -> Any:
        raise ValueError("bad html")

    filings[4].obj = broken_obj  # type: ignore[method-assign]
    result = run_fetch(FakeCompany(filings, standard_statements()), tmp_path)
    assert result.current.sections == {}
    assert "no_sections_extracted" in codes(result)
    assert "filing_parse_failed" in codes(result)


def test_missing_comparables_trigger_full_history_and_warnings(tmp_path):
    filings = [f for f in standard_filings() if f.accession_no in {ACC_CURRENT, ACC_EARNINGS_8K}]
    company = FakeCompany(filings, standard_statements())
    result = run_fetch(company, tmp_path)
    assert result.prior_sequential is None
    assert result.prior_year is None
    assert company.full_loads > 0
    assert "prior_sequential_not_found" in codes(result)
    assert "prior_year_not_found" in codes(result)


def test_10k_run_has_no_prior_year_and_annual_label(tmp_path):
    result = run_fetch(
        FakeCompany(standard_filings(), standard_statements()), tmp_path, form="10-K"
    )
    assert result.form == "10-K"
    assert result.current.filing.fiscal_period_label == "FY 2025"  # date-derived (no dei)
    assert result.prior_sequential.filing.period_of_report == date(2024, 12, 28)
    assert result.prior_sequential.filing.fiscal_period_label == "FY 2024"
    assert result.prior_year is None
    assert "prior_year_not_found" not in codes(result)
    assert "earnings_release_not_found" in codes(result)  # no 2.02 8-K in Dec 2025-Feb 2026


def test_amended_current_filing_is_flagged(tmp_path):
    filings = standard_filings()
    filings.append(FakeFiling("10-Q/A", date(2026, 11, 20), "0001234567-26-000199", "2026-09-26"))
    result = run_fetch(
        FakeCompany(filings, standard_statements()), tmp_path, include_amendments=True
    )
    assert result.form == "10-Q/A"
    assert "current_filing_is_amendment" in codes(result)
    assert result.prior_sequential.filing.accession_number == ACC_PRIOR_SEQ
    default = run_fetch(FakeCompany(filings, standard_statements()), tmp_path / "other")
    assert default.form == "10-Q"


def test_unverifiable_label_and_missing_release_and_truncated_transcript(tmp_path):
    filings = [f for f in standard_filings() if f.form != "8-K"]
    statements = standard_statements()
    statements[("income_statement", "quarterly")] = RuntimeError("boom")
    statements[("cash_flow_statement", "quarterly")] = None
    statements[("balance_sheet", "quarterly")] = None
    _write(tmp_path / "transcripts" / "ACME" / "call.txt", "z" * 120_001, 1_800_000_000)
    result = run_fetch(FakeCompany(filings, statements), tmp_path)
    assert result.current.filing.fiscal_period_label is None
    assert result.earnings_release is None
    assert result.transcript.truncated is True
    for code in (
        "statement_fetch_failed",
        "fiscal_period_label_unverified",
        "earnings_release_not_found",
        "transcript_truncated",
    ):
        assert code in codes(result)


def test_unknown_and_invalid_tickers(tmp_path):
    class CompanyNotFoundError(Exception):
        pass

    def not_found(ticker: str) -> Any:
        raise CompanyNotFoundError(ticker)

    with pytest.raises(FetchError, match="Unknown ticker 'ZZZZ'"):
        fetch_analysis_inputs(
            "zzzz",
            company_factory=not_found,
            cache_dir=tmp_path / "c",
            transcripts_dir=tmp_path / "t",
        )

    def offline(ticker: str) -> Any:
        raise ConnectionError("network down")

    with pytest.raises(FetchError, match="network down"):
        fetch_analysis_inputs(
            "AMD", company_factory=offline, cache_dir=tmp_path / "c", transcripts_dir=tmp_path / "t"
        )
    for bad in ("", "  ", "../etc", "A B", "WAYTOOLONGTICKER"):
        with pytest.raises(FetchError, match="Invalid ticker"):
            normalize_ticker(bad)
    assert normalize_ticker(" brk-b ") == "BRK-B"


def test_no_periodic_filing_raises(tmp_path):
    filings = [f for f in standard_filings() if f.form == "8-K"]
    company = FakeCompany(filings, standard_statements())
    with pytest.raises(FetchError, match="No 10-Q or 10-K"):
        run_fetch(company, tmp_path)
    with pytest.raises(FetchError, match="No 10-K"):
        run_fetch(
            FakeCompany([f for f in standard_filings() if f.form != "10-K"]), tmp_path, form="10-K"
        )


def test_bad_explicit_transcript_fails_before_network(tmp_path):
    def never(ticker: str) -> Any:
        raise AssertionError("must not be called")

    with pytest.raises(FetchError, match="Transcript file not found"):
        fetch_analysis_inputs(
            "ACME",
            company_factory=never,
            transcript_path=tmp_path / "missing.md",
            cache_dir=tmp_path / "c",
        )


def test_invalid_arguments(tmp_path):
    company = FakeCompany(standard_filings(), standard_statements())
    with pytest.raises(ValueError):
        run_fetch(company, tmp_path, form="8-K")
    with pytest.raises(ValueError):
        run_fetch(company, tmp_path, quarters=0)
