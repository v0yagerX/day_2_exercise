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
from datetime import date, datetime, timedelta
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
from earnings_analyzer.metrics import summarize_statements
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
        xbrl_facts: list[dict[str, Any]] | None = None,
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
        self._xbrl_facts = xbrl_facts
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
        rows = list(self._xbrl_facts or [])
        return SimpleNamespace(
            entity_info=self._dei, facts=SimpleNamespace(get_facts=lambda: list(rows))
        )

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
        facts: list[SimpleNamespace] | None = None,
    ) -> None:
        self.cik = CIK
        self.name = name
        self.filings = filings
        self.statements = statements or {}
        self.forbid_statements = forbid_statements
        self.calls: Counter[str] = Counter()
        self.periods: dict[str, int] = {}
        self.full_loads = 0
        if facts is not None:
            self.facts = facts  # edgartools ``Company.facts`` (EntityFacts) is iterable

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
        self.periods[f"{method}:{period}"] = periods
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

    # FET-1: a conflict where only one label is a column is never resolved by name alone
    # (HD 10-K: edgartools' "FY 2025" column holds the year before the filing's FY 2025).
    label, warnings = choose_fiscal_period_label(
        "10-K", dei_label="FY 2025", date_label="FY 2026", available=YEARS
    )
    assert label is None
    assert [w.code for w in warnings] == ["fiscal_period_label_unverified"]
    assert "only FY 2025 is a statement column" in warnings[0].message

    label, warnings = choose_fiscal_period_label(
        "10-Q", dei_label=None, date_label="Q4 2026", available=QUARTERS
    )
    assert label is None
    assert [w.code for w in warnings] == ["fiscal_period_label_unverified"]
    assert "newest column Q3 2026" in warnings[0].message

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


def datetime_to_ts(day: date) -> float:
    """Local-time POSIX timestamp of noon on ``day`` (for ``os.utime``)."""
    return datetime(day.year, day.month, day.day, 12).timestamp()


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
    # RPT-4: one info note for all cache trouble, plain English, no OS/Python reprs.
    cache_notes = [w for w in result.warnings if w.code == "cache_problems"]
    assert len(cache_notes) == 1 and cache_notes[0].severity == "info"
    assert "2 cache files could not be used" in cache_notes[0].message
    assert "not valid JSON" in cache_notes[0].message
    assert "written by a different version of the analyzer" in cache_notes[0].message
    assert "Error" not in cache_notes[0].message
    assert company.calls["income_statement:quarterly"] == 1
    assert result.current.filing.fiscal_period_label == "Q3 2026"
    # Both files were rewritten with valid content: the next run is fully cached again.
    third = run_fetch(
        FakeCompany(standard_filings(forbid_network=True), forbid_statements=True), tmp_path
    )
    assert third.from_cache is True
    assert "cache_problems" not in codes(third)


def test_cache_entry_for_wrong_accession_is_rejected(tmp_path):
    cache = FilingCache(tmp_path)
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    source = tmp_path / "cache" / "ACME" / f"{ACC_PRIOR_SEQ}.json"
    (tmp_path / f"{ACC_PRIOR_YEAR}.json").write_text(source.read_text(), encoding="utf-8")
    warnings: list = []
    assert cache.load(ACC_PRIOR_YEAR, "filing_sections", warnings) is None
    assert warnings == []  # recorded on the cache, summarized once per run
    assert cache.read_problems == {f"{ACC_PRIOR_YEAR}.json": "holds data for a different filing"}
    assert cache.problems_warning().code == "cache_problems"
    assert cache.load(ACC_PRIOR_YEAR, "earnings_release") is None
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
    assert "could not be extracted (unexpected error)" in result.warnings[0].message
    assert "NotImplementedError" not in result.warnings[0].message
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


# ---------------------------------------------------------------------------
# Statement reconciliation against the reported XBRL facts (FET-1..FET-7, MET-3)
# ---------------------------------------------------------------------------


def company_fact(
    concept: str,
    value: float,
    end: date,
    start: date | None = None,
    *,
    filed: date,
    accession: str,
    form: str = "10-Q",
    dimensions: dict[str, str] | None = None,
) -> SimpleNamespace:
    """Shaped like edgartools ``FinancialFact`` (an item of ``Company.facts``)."""
    return SimpleNamespace(
        concept=f"us-gaap:{concept}",
        label=concept,
        value=value,
        numeric_value=value,
        unit="USD",
        period_start=start,
        period_end=end,
        period_type="instant" if start is None else "duration",
        filing_date=filed,
        form_type=form,
        accession=accession,
        dimensions=dimensions or {},
    )


def xbrl_row(
    concept: str, value: float, end: date, start: date | None = None, **extra: Any
) -> dict[str, Any]:
    """Shaped like a row of edgartools ``XBRL.facts.get_facts()``."""
    row: dict[str, Any] = {
        "concept": concept if ":" in concept else f"us-gaap:{concept}",
        "label": concept,
        "numeric_value": value,
        "unit_ref": "usd",
        "is_dimensioned": False,
        "is_nil": False,
    }
    if start is None:
        row.update(period_type="instant", period_instant=end.isoformat())
    else:
        row.update(
            period_type="duration", period_start=start.isoformat(), period_end=end.isoformat()
        )
    row.update(extra)
    return row


def record(
    concept: str,
    value: float,
    end: date,
    start: date | None = None,
    *,
    filed: date,
    accession: str,
) -> fetcher.FactRecord:
    return fetcher.FactRecord(
        concept=concept, value=value, end=end, start=start, filed=filed, accession=accession
    )


def assert_plain_english(warnings: list) -> None:
    for warning in warnings:
        assert "None" not in warning.message, warning.message
        assert "Traceback" not in warning.message
        assert "['" not in warning.message and "('" not in warning.message


def metric(summary: Any, key: str) -> Any:
    found = summary.metric(key)
    assert found is not None, key
    return found


# -- An HD-like retailer: 52/53-week fiscal years ending on the Sunday nearest Jan 31 ------
#
# dei labels the year ending 2026-02-01 "FY 2025" and the quarter ending 2026-11-01
# "Q3 2026"; the period end date alone implies Q3 2027. edgartools labels every column one
# fiscal year ahead and drops the newest period, so its "Q3 2026" column holds the quarter
# ended 2025-11-02 (41.352B) instead of the filing's quarter (43.398B).

HD_FY = {
    # fy: (start, (q1_end, q2_end, q3_end), fy_end, (q1, q2, q3) revenue, FY revenue)
    2023: (
        date(2023, 1, 30),
        (date(2023, 4, 30), date(2023, 7, 30), date(2023, 10, 29)),
        date(2024, 1, 28),
        (37.257e9, 42.916e9, 37.710e9),
        152.669e9,
    ),
    2024: (
        date(2024, 1, 29),
        (date(2024, 4, 28), date(2024, 7, 28), date(2024, 10, 27)),
        date(2025, 2, 2),
        (36.418e9, 43.175e9, 40.217e9),
        159.514e9,
    ),
    2025: (
        date(2025, 2, 3),
        (date(2025, 5, 4), date(2025, 8, 3), date(2025, 11, 2)),
        date(2026, 2, 1),
        (39.856e9, 45.277e9, 41.352e9),
        164.683e9,
    ),
    2026: (
        date(2026, 2, 2),
        (date(2026, 5, 3), date(2026, 8, 2), date(2026, 11, 1)),
        None,
        (41.207e9, 47.861e9, 43.398e9),
        None,
    ),
}
HD_DEI_Q3 = {
    "fiscal_period": "Q3",
    "fiscal_year": "2026",
    "fiscal_year_end_month": 2,
    "fiscal_year_end_day": 1,
}
HD_DEI_FY = {**HD_DEI_Q3, "fiscal_period": "FY", "fiscal_year": "2025"}


def hd_accession(fy: int, quarter: int) -> str:
    """10-Q of ``quarter`` (1-3) or the 10-K (4) of fiscal year ``fy``."""
    return f"0001628280-{(fy + 1) % 100:02d}-{fy % 100 * 10 + quarter:06d}"


def hd_filed(fy: int, quarter: int) -> date:
    _, q_ends, fy_end, *_ = HD_FY[fy]
    return (q_ends[quarter - 1] if quarter < 4 else fy_end) + timedelta(days=24)


def hd_quarters(fy: int) -> list[tuple[date, date, float]]:
    """Discrete quarters ``(start, end, revenue)`` of ``fy`` (Q4 = FY - 9 months)."""
    start, q_ends, fy_end, revenue, fy_revenue = HD_FY[fy]
    starts = [start, *(e + timedelta(days=1) for e in q_ends)]
    quarters = [(starts[i], q_ends[i], revenue[i]) for i in range(3)]
    if fy_end is not None:
        quarters.append((starts[3], fy_end, fy_revenue - sum(revenue)))
    return quarters


def hd_filing_facts(fy: int, quarter: int) -> list[tuple[str, float, date, date | None]]:
    """``(concept, value, end, start)`` the 10-Q/10-K reports for its own period: 3-month and
    year-to-date income, year-to-date cash flows (as filed) and period-end balances."""
    start, q_ends, fy_end, *_ = HD_FY[fy]
    quarters = hd_quarters(fy)
    end = q_ends[quarter - 1] if quarter < 4 else fy_end
    ytd_revenue = sum(r for *_, r in quarters[:quarter])
    facts: list[tuple[str, float, date, date | None]] = [
        ("RevenueFromContractWithCustomerExcludingAssessedTax", ytd_revenue, end, start),
        ("NetIncomeLoss", round(ytd_revenue * 0.0855), end, start),
        ("NetCashProvidedByUsedInOperatingActivities", round(ytd_revenue * 0.1), end, start),
        ("PaymentsToAcquireProductiveAssets", round(ytd_revenue * 0.021), end, start),
        (
            "CashAndCashEquivalentsAtCarryingValue",
            round(quarters[quarter - 1][2] * 0.04),
            end,
            None,
        ),
    ]
    if quarter < 4:
        q_start, q_end, revenue = quarters[quarter - 1]
        facts += [
            ("RevenueFromContractWithCustomerExcludingAssessedTax", revenue, q_end, q_start),
            ("NetIncomeLoss", round(revenue * 0.0855), q_end, q_start),
        ]
    return list({(c, e, s): (c, v, e, s) for c, v, e, s in facts}.values())


def hd_company_facts(*, exclude: set[str] = frozenset()) -> list[SimpleNamespace]:
    facts = []
    for fy, (_, _, fy_end, *_) in HD_FY.items():
        for quarter in (1, 2, 3, 4):
            if quarter == 4 and fy_end is None:
                continue
            accession = hd_accession(fy, quarter)
            if accession in exclude:
                continue
            for concept, value, end, start in hd_filing_facts(fy, quarter):
                facts.append(
                    company_fact(
                        concept,
                        value,
                        end,
                        start,
                        filed=hd_filed(fy, quarter),
                        accession=accession,
                        form="10-K" if quarter == 4 else "10-Q",
                    )
                )
    # Segment facts are dimensional: never used.
    facts.append(
        company_fact(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            1.0,
            date(2026, 11, 1),
            date(2026, 8, 3),
            filed=hd_filed(2026, 3),
            accession=hd_accession(2026, 3),
            dimensions={"srt:ProductOrServiceAxis": "Lumber"},
        )
    )
    return facts


def hd_xbrl_rows(fy: int, quarter: int) -> list[dict[str, Any]]:
    rows = [xbrl_row(c, v, e, s) for c, v, e, s in hd_filing_facts(fy, quarter)]
    # The prior-year comparatives, a segment breakdown and dei facts are present too.
    rows += [xbrl_row(c, v, e, s) for c, v, e, s in hd_filing_facts(fy - 1, quarter)]
    q_start, q_end, _ = hd_quarters(fy)[min(quarter, 3) - 1]
    rows.append(
        xbrl_row(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            5.0e9,
            q_end,
            q_start,
            is_dimensioned=True,
            dim_srt_ProductOrServiceAxis="Lumber",
        )
    )
    rows.append(xbrl_row("dei:EntityCommonStockSharesOutstanding", 994e6, q_end))
    return rows


def hd_frames() -> dict[tuple[str, str], Any]:
    """edgartools frames for HD: every column labelled one fiscal year ahead of dei."""
    shifted = {
        f"Q{q} {fy + 1}": hd_quarters(fy)[q - 1][2]
        for fy in (2023, 2024, 2025)
        for q in (1, 2, 3, 4)
    }
    quarterly_revenue = {label: shifted[label] for label in QUARTERS}
    income_q = edgar_frame(
        [
            ("RevenueFromContractWithCustomerExcludingAssessedTax", "Net Sales", quarterly_revenue),
            ("NetIncomeLoss", "Net Earnings", {k: round(v * 0.0855) for k, v in shifted.items()}),
            ("EarningsPerShareDiluted", "Diluted EPS", dict.fromkeys(QUARTERS, 0.0)),
        ],
        QUARTERS,
    )
    cash_flow_q = edgar_frame(
        [
            (
                "NetCashProvidedByUsedInOperatingActivities",
                "Operating cash flow",
                {k: round(v * 0.1) for k, v in quarterly_revenue.items()},
            )
        ],
        QUARTERS,
    )
    balance_q = edgar_frame(
        [("StockholdersEquity", "Equity", dict.fromkeys(BS_QUARTERS, 1.0e9))], BS_QUARTERS
    )
    annual_revenue = {"FY 2025": 159.514e9, "FY 2024": 152.669e9, "FY 2023": 157.403e9}
    income_a = edgar_frame(
        [
            ("RevenueFromContractWithCustomerExcludingAssessedTax", "Net Sales", annual_revenue),
            (
                "NetIncomeLoss",
                "Net Earnings",
                {k: round(v * 0.0855) for k, v in annual_revenue.items()},
            ),
        ],
        YEARS,
    )
    cash_flow_a = edgar_frame(
        [
            (
                "NetCashProvidedByUsedInOperatingActivities",
                "Operating cash flow",
                {k: round(v * 0.1) for k, v in annual_revenue.items()},
            )
        ],
        YEARS,
    )
    balance_a = edgar_frame([("StockholdersEquity", "Equity", dict.fromkeys(YEARS, 1.0e9))], YEARS)
    return {
        ("income_statement", "quarterly"): income_q,
        ("income_statement", "annual"): income_a,
        ("cash_flow_statement", "quarterly"): cash_flow_q,
        ("cash_flow_statement", "annual"): cash_flow_a,
        ("balance_sheet", "quarterly"): balance_q,
        ("balance_sheet", "annual"): balance_a,
    }


def hd_filings() -> list[FakeFiling]:
    filings = [
        FakeFiling(
            "10-Q",
            hd_filed(2026, 3),
            hd_accession(2026, 3),
            "2026-11-01",
            dei=HD_DEI_Q3,
            xbrl_facts=hd_xbrl_rows(2026, 3),
        ),
        FakeFiling("8-K", date(2026, 11, 18), "0000354950-26-000100", "2026-11-18", items="2.02"),
    ]
    for fy, quarter in [
        (2026, 2),
        (2026, 1),
        (2025, 4),
        (2025, 3),
        (2025, 2),
        (2025, 1),
        (2024, 4),
    ]:
        _, q_ends, fy_end, *_ = HD_FY[fy]
        end = q_ends[quarter - 1] if quarter < 4 else fy_end
        filings.append(
            FakeFiling(
                "10-K" if quarter == 4 else "10-Q",
                hd_filed(fy, quarter),
                hd_accession(fy, quarter),
                end.isoformat(),
                dei=HD_DEI_FY if (fy, quarter) == (2025, 4) else None,
                xbrl_facts=hd_xbrl_rows(fy, quarter) if (fy, quarter) == (2025, 4) else None,
            )
        )
    return filings


def test_hd_like_10q_year_ago_column_is_not_presented_as_current(tmp_path):
    # FET-1: company facts lag the filing; the filing's own XBRL supplies its period.
    current = hd_accession(2026, 3)
    company = FakeCompany(hd_filings(), hd_frames(), facts=hd_company_facts(exclude={current}))
    result = run_fetch(company, tmp_path)

    assert result.current.filing.fiscal_period_label == "Q3 2026"  # the filing's own dei label
    income = {row.concept: row for row in result.statements.income_quarterly.rows}
    revenue = income["RevenueFromContractWithCustomerExcludingAssessedTax"].values
    assert revenue["Q3 2026"] == 43.398e9  # not the year-ago 41.352e9 edgartools labels Q3 2026
    assert revenue["Q3 2025"] == 41.352e9
    assert revenue["Q4 2025"] == pytest.approx(164.683e9 - (39.856e9 + 45.277e9 + 41.352e9))
    assert result.statements.income_quarterly.periods[0] == "Q3 2026"
    assert result.statements.income_annual.periods == ["FY 2025", "FY 2024", "FY 2023"]
    annual = {row.concept: row for row in result.statements.income_annual.rows}
    assert annual["RevenueFromContractWithCustomerExcludingAssessedTax"].values["FY 2025"] == (
        164.683e9
    )
    # Comparables are labelled by their period end, never the same column as the current one.
    assert result.prior_sequential.filing.fiscal_period_label == "Q2 2026"
    assert result.prior_year.filing.fiscal_period_label == "Q3 2025"

    (rebuilt,) = [w for w in result.warnings if w.code == "statements_rebuilt_from_facts"]
    assert rebuilt.severity == "info"
    assert "quarter ended 2026-11-01" in rebuilt.message
    for code in (
        "fiscal_period_label_unverified",
        "statement_columns_stale",
        "fiscal_period_label_inconsistent",
    ):
        assert code not in codes(result)
    assert_plain_english(result.warnings)

    summary = summarize_statements(result.statements, current_period="Q3 2026")
    assert metric(summary, "revenue").current == 43.398e9
    assert metric(summary, "revenue").prior_yoy == 41.352e9
    # Capex is only reported year-to-date: Q3 = 9 months - 6 months (FET-4, HD capex/FCF).
    capex = metric(summary, "capex").current
    assert capex == pytest.approx(43.398e9 * 0.021, rel=1e-6)
    assert metric(summary, "free_cash_flow").current == pytest.approx(
        43.398e9 * 0.1 - capex, rel=1e-6
    )
    # The snapshot is complete: the next run is served from the cache.
    stored = json.loads((tmp_path / "cache" / "ACME" / f"{current}.json").read_text())
    assert stored["analysis"]["provisional"] is False
    assert stored["analysis"]["statements_version"] == fetcher.STATEMENTS_VERSION
    assert stored["analysis"]["period_ends"]["Q3 2026"] == "2026-11-01"


def test_hd_like_10k_annual_twin_and_extra_periods(tmp_path):
    # FET-1 annual twin; MET-3: three newer 10-Qs exist, so three more quarters are requested.
    company = FakeCompany(hd_filings(), hd_frames(), facts=hd_company_facts())
    result = run_fetch(company, tmp_path, form="10-K")

    assert result.current.filing.fiscal_period_label == "FY 2025"
    annual = {row.concept: row for row in result.statements.income_annual.rows}
    revenue = annual["RevenueFromContractWithCustomerExcludingAssessedTax"].values
    assert revenue["FY 2025"] == 164.683e9  # not the 159.514e9 edgartools labels FY 2025
    assert revenue["FY 2024"] == 159.514e9
    assert result.prior_sequential.filing.fiscal_period_label == "FY 2024"
    assert company.periods["income_statement:quarterly"] == 8 + 3
    assert company.periods["income_statement:annual"] == 3
    # The analyzed fiscal year ends the tables; later quarters are not presented.
    assert result.statements.income_quarterly.periods[0] == "Q4 2025"
    summary = summarize_statements(
        result.statements, period_basis="annual", current_period="FY 2025"
    )
    assert metric(summary, "revenue").current == 164.683e9
    assert metric(summary, "revenue").prior_yoy == 159.514e9
    assert_plain_english(result.warnings)


def test_reconcile_without_any_fact_leaves_hd_like_label_unverified():
    # No facts at all (XBRL unreadable, company facts unavailable): a dei/date conflict with
    # only one matching column name is not trusted.
    statements, _ = fetch_financial_statements(FakeCompany([], hd_frames()))
    resolution = fetcher.reconcile_statements(
        statements,
        form="10-Q",
        period_of_report=date(2026, 11, 1),
        dei_label="Q3 2026",
        date_label="Q3 2027",
        pool=fetcher.FactPool(),
        accession=hd_accession(2026, 3),
    )
    assert resolution.label is None
    assert resolution.provisional is True
    assert [w.code for w in resolution.warnings] == ["fiscal_period_label_unverified"]
    assert resolution.warnings[0].message.endswith(fetcher._REFETCH_NOTE)


def test_label_verified_by_values_aehr_like(tmp_path):
    # FET-2: dei fiscal-year-end month mis-tagged as December makes the date imply Q3 2026;
    # the filing's own values sit in the Q1 2027 column.
    periods = ["Q1 2027", "Q4 2026", "Q3 2026", "Q2 2026", "Q1 2026", "Q4 2025"]
    revenue = dict(
        zip(periods, [33.007e6, 18.835e6, 10.313e6, 14.0e6, 10.969e6, 18.0e6], strict=True)
    )
    net_income = dict(zip(periods, [7.181e6, 1.391e6, -1.2e6, 0.1e6, -2.084e6, 2.0e6], strict=True))
    frames = standard_statements()
    frames[("income_statement", "quarterly")] = edgar_frame(
        [
            ("Revenues", "Revenue", revenue),
            ("NetIncomeLoss", "Net income", net_income),
        ],
        periods,
    )
    accession = "0001654954-26-009601"
    rows = [
        xbrl_row("Revenues", 33.007e6, date(2026, 9, 25), date(2026, 6, 27)),
        xbrl_row("NetIncomeLoss", 7.181e6, date(2026, 9, 25), date(2026, 6, 27)),
        xbrl_row("Revenues", 10.969e6, date(2025, 9, 26), date(2025, 6, 28)),
        xbrl_row("NetIncomeLoss", -2.084e6, date(2025, 9, 26), date(2025, 6, 28)),
    ]
    dei = {
        "fiscal_period": "Q1",
        "fiscal_year": "2027",
        "fiscal_year_end_month": 12,
        "fiscal_year_end_day": 31,
    }
    filings = [
        FakeFiling("10-Q", date(2026, 11, 6), accession, "2026-09-25", dei=dei, xbrl_facts=rows),
        FakeFiling("10-K", date(2026, 8, 10), "0001654954-26-007000", "2026-05-29"),
        FakeFiling("10-Q", date(2026, 4, 8), "0001654954-26-003348", "2026-02-27"),
    ]
    result = run_fetch(FakeCompany(filings, frames), tmp_path)

    assert result.current.filing.fiscal_period_label == "Q1 2027"
    (conflict,) = [w for w in result.warnings if w.code == "fiscal_period_label_conflict"]
    assert conflict.severity == "info"  # resolved by the filing's own values
    assert "Q1 2027 statement column holds the values" in conflict.message
    assert "fiscal_period_label_unverified" not in codes(result)
    summary = summarize_statements(result.statements, current_period="Q1 2027")
    assert metric(summary, "revenue").current == 33.007e6
    assert_plain_english(result.warnings)


def test_select_fiscal_period_label_verifier_and_newer_column_rules():
    aehr = ["Q1 2027", "Q4 2026", "Q3 2026", "Q2 2026"]
    # Without a verifier a conflict between two existing columns picks the newer column.
    choice = fetcher.select_fiscal_period_label(
        "10-Q", dei_label="Q1 2027", date_label="Q3 2026", available=aehr
    )
    assert (choice.label, choice.status) == ("Q1 2027", "accepted")
    assert [(w.code, w.severity) for w in choice.warnings] == [
        ("fiscal_period_label_conflict", "warning")
    ]
    # The value match wins over the 10-Q date-label preference.
    choice = fetcher.select_fiscal_period_label(
        "10-Q",
        dei_label="Q1 2027",
        date_label="Q3 2026",
        available=aehr,
        verify=lambda label: label == "Q1 2027",
    )
    assert (choice.label, choice.status) == ("Q1 2027", "verified")
    # Every candidate column refuted (HD): no label, never the newest column by default.
    choice = fetcher.select_fiscal_period_label(
        "10-Q",
        dei_label="Q3 2026",
        date_label="Q3 2027",
        available=QUARTERS,
        verify=lambda label: False,
    )
    assert (choice.label, choice.status) == (None, "refuted")
    label, warnings = choose_fiscal_period_label(
        "10-Q",
        dei_label="Q3 2026",
        date_label="Q3 2027",
        available=QUARTERS,
        verify=lambda label: False,
    )
    assert label is None
    assert [(w.code, w.severity) for w in warnings] == [("statement_columns_stale", "warning")]
    # Values that cannot be compared leave the name-only rules in force.
    choice = fetcher.select_fiscal_period_label(
        "10-Q",
        dei_label="Q3 2026",
        date_label="Q3 2026",
        available=QUARTERS,
        verify=lambda label: None,
    )
    assert (choice.label, choice.status) == ("Q3 2026", "accepted")


# -- Per-share restatement after a stock split (ORLY 15:1 in June 2025) ----------------------

ORLY_FY = {
    2025: (date(2025, 1, 1), date(2025, 12, 31)),
    2024: (date(2024, 1, 1), date(2024, 12, 31)),
    2023: (date(2023, 1, 1), date(2023, 12, 31)),
}
ORLY_10K = {
    2023: ("0000898173-24-000010", date(2024, 2, 28)),
    2024: ("0000898173-25-000008", date(2025, 2, 28)),
    2025: ("0000898173-26-000009", date(2026, 2, 27)),
}


def orly_pool() -> fetcher.FactPool:
    revenue = {2025: 17.782e9, 2024: 16.708e9, 2023: 15.812e9}
    net_income = {2025: 2.538e9, 2024: 2.387e9, 2023: 2.347e9}
    # (fiscal year reported, 10-K that reported it) -> (diluted EPS, diluted shares)
    per_share = {
        (2023, 2023): (38.47, 61.0e6),
        (2023, 2024): (38.47, 61.0e6),
        (2023, 2025): (2.56, 915.0e6),
        (2024, 2024): (40.66, 58.705e6),
        (2024, 2025): (2.71, 880.572e6),
        (2025, 2025): (2.97, 854.6e6),
    }
    records = []
    for (fy, filed_in), (eps, shares) in per_share.items():
        start, end = ORLY_FY[fy]
        accession, filed = ORLY_10K[filed_in]
        records += [
            record("EarningsPerShareDiluted", eps, end, start, filed=filed, accession=accession),
            record(
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                shares,
                end,
                start,
                filed=filed,
                accession=accession,
            ),
            record("Revenues", revenue[fy], end, start, filed=filed, accession=accession),
            record("NetIncomeLoss", net_income[fy], end, start, filed=filed, accession=accession),
        ]
    return fetcher.FactPool(records)


def test_per_share_values_restated_onto_split_adjusted_basis_orly_like():
    # FET-3 item 1: edgartools' annual table keeps the pre-split FY 2024/2023 figures.
    years = ["FY 2025", "FY 2024", "FY 2023"]
    income_annual = _table(
        "income",
        "annual",
        years,
        {
            "Revenues": [17.782e9, 16.708e9, 15.812e9],
            "NetIncomeLoss": [2.538e9, 2.387e9, 2.347e9],
            "EarningsPerShareDiluted": [2.97, 40.66, 38.47],
            "WeightedAverageNumberOfDilutedSharesOutstanding": [854.6e6, 58.705e6, 61.0e6],
        },
    )
    statements = fetcher.FinancialStatements(income_annual=income_annual)
    accession, filed = ORLY_10K[2025]
    resolution = fetcher.reconcile_statements(
        statements,
        form="10-K",
        period_of_report=date(2025, 12, 31),
        dei_label="FY 2025",
        date_label="FY 2025",
        pool=orly_pool(),
        accession=accession,
        as_of=filed,
    )
    assert (resolution.label, resolution.label_status) == ("FY 2025", "verified")
    rows = {row.concept: row.values for row in resolution.statements.income_annual.rows}
    assert rows["EarningsPerShareDiluted"] == {"FY 2025": 2.97, "FY 2024": 2.71, "FY 2023": 2.56}
    assert rows["WeightedAverageNumberOfDilutedSharesOutstanding"]["FY 2024"] == 880.572e6
    assert rows["Revenues"]["FY 2024"] == 16.708e9  # amounts are never touched
    (restated,) = [w for w in resolution.warnings if w.code == "per_share_restated"]
    assert restated.severity == "info"
    assert "EarningsPerShareDiluted FY 2024 40.66 -> 2.71" in restated.message
    assert_plain_english(resolution.warnings)

    summary = summarize_statements(
        resolution.statements, period_basis="annual", current_period="FY 2025"
    )
    eps = metric(summary, "eps_diluted")
    assert (eps.current, eps.prior_yoy) == (2.97, 2.71)
    assert eps.yoy_delta == pytest.approx((2.97 / 2.71 - 1) * 100, abs=1e-3)


# -- A first 10-K after 40-F reporting (UROY-like, fiscal years ending April 30) -----------
#
# The 10-K reports FY 2026 and its FY 2025 / FY 2024 comparatives (SEC company facts carry
# them, filed with that 10-K), but edgartools' annual frames only hold the FY 2026 column.

UROY_FIRST_10K = ("0001193125-26-321135", date(2026, 7, 28))
UROY_YEARS = {
    # fy: (start, end, revenue, net income, diluted EPS, diluted shares)
    2026: (date(2025, 5, 1), date(2026, 4, 30), 186.807e6, 40.249e6, 0.29, 139_416_613),
    2025: (date(2024, 5, 1), date(2025, 4, 30), 11.213e6, -4.509e6, -0.04, 126_795_491),
    2024: (date(2023, 5, 1), date(2024, 4, 30), 42.729e6, 13.705e6, 0.12, 115_155_252),
}
UROY_CASH = {date(2026, 4, 30): 241.889e6, date(2025, 4, 30): 9.374e6, date(2024, 4, 30): 6.9e6}


def uroy_pool(*, with_comparatives: bool = True) -> fetcher.FactPool:
    accession, filed = UROY_FIRST_10K
    records = []
    for fy, (start, end, revenue, net_income, eps, shares) in UROY_YEARS.items():
        if fy != 2026 and not with_comparatives:
            continue
        for concept, value in (
            ("RevenueFromContractWithCustomerExcludingAssessedTax", revenue),
            ("NetIncomeLoss", net_income),
            ("EarningsPerShareDiluted", eps),
            ("WeightedAverageNumberOfDilutedSharesOutstanding", shares),
        ):
            records.append(record(concept, value, end, start, filed=filed, accession=accession))
    for end, cash in UROY_CASH.items():
        if end.year == 2026 or with_comparatives:
            records.append(
                record(
                    "CashAndCashEquivalentsAtCarryingValue",
                    cash,
                    end,
                    filed=filed,
                    accession=accession,
                )
            )
    return fetcher.FactPool(records)


def uroy_statements() -> fetcher.FinancialStatements:
    *_, revenue, net_income, eps, shares = UROY_YEARS[2026]
    income_annual = _table(
        "income",
        "annual",
        ["FY 2026"],
        {
            "RevenueFromContractWithCustomerExcludingAssessedTax": [revenue],
            "NetIncomeLoss": [net_income],
            "EarningsPerShareDiluted": [eps],
            "WeightedAverageNumberOfDilutedSharesOutstanding": [shares],
        },
    )
    balance_annual = _table(
        "balance_sheet",
        "annual",
        ["FY 2026"],
        {"CashAndCashEquivalentsAtCarryingValue": [UROY_CASH[date(2026, 4, 30)]]},
    )
    return fetcher.FinancialStatements(
        income_annual=income_annual, balance_sheet_annual=balance_annual
    )


def _reconcile_uroy(pool: fetcher.FactPool) -> fetcher.StatementResolution:
    accession, filed = UROY_FIRST_10K
    return fetcher.reconcile_statements(
        uroy_statements(),
        form="10-K",
        period_of_report=date(2026, 4, 30),
        dei_label="FY 2026",
        date_label="FY 2026",
        pool=pool,
        accession=accession,
        as_of=filed,
    )


def test_missing_prior_year_column_is_rebuilt_from_the_filings_facts_uroy_like():
    resolution = _reconcile_uroy(uroy_pool())
    assert (resolution.label, resolution.label_status) == ("FY 2026", "verified")
    income = resolution.statements.income_annual
    assert income.periods == ["FY 2026", "FY 2025", "FY 2024"]
    rows = {row.concept: row.values for row in income.rows}
    assert rows["RevenueFromContractWithCustomerExcludingAssessedTax"]["FY 2025"] == 11.213e6
    assert rows["NetIncomeLoss"]["FY 2025"] == -4.509e6
    balance = resolution.statements.balance_sheet_annual
    assert balance.periods[:2] == ["FY 2026", "FY 2025"]
    (rebuilt,) = [w for w in resolution.warnings if w.code == "statements_rebuilt_from_facts"]
    assert rebuilt.severity == "info"
    assert "income annual (no FY 2025 column)" in rebuilt.message
    assert "balance sheet annual (no FY 2025 column)" in rebuilt.message
    assert resolution.period_ends["FY 2025"] == date(2025, 4, 30)
    assert_plain_english(resolution.warnings)

    summary = summarize_statements(
        resolution.statements, period_basis="annual", current_period="FY 2026"
    )
    revenue = metric(summary, "revenue")
    assert (revenue.current, revenue.prior_yoy) == (186.807e6, 11.213e6)
    assert metric(summary, "diluted_shares").yoy_delta == pytest.approx(
        (139_416_613 / 126_795_491 - 1) * 100, abs=1e-3
    )
    assert "period_not_found" not in {w.code for w in summary.warnings}


def test_missing_prior_year_column_without_facts_keeps_the_frame():
    resolution = _reconcile_uroy(uroy_pool(with_comparatives=False))
    assert resolution.label == "FY 2026"
    assert resolution.statements.income_annual.periods == ["FY 2026"]
    assert "statements_rebuilt_from_facts" not in {w.code for w in resolution.warnings}


def test_comparison_labels():
    assert fetcher.comparison_labels("FY 2026") == ["FY 2025"]
    assert fetcher.comparison_labels("Q1 2027") == ["Q4 2026", "Q1 2026"]
    assert fetcher.comparison_labels("Q3 2026") == ["Q2 2026", "Q3 2025"]
    assert fetcher.comparison_labels("not a label") == []


def test_restatement_filed_after_the_analyzed_filing_is_ignored():
    # A value equal to what was on file when the analyzed 10-K was filed is kept as is.
    income_annual = _table(
        "income",
        "annual",
        ["FY 2024", "FY 2023"],
        {
            "Revenues": [16.708e9, 15.812e9],
            "NetIncomeLoss": [2.387e9, 2.347e9],
            "EarningsPerShareDiluted": [40.66, 38.47],
        },
    )
    accession, filed = ORLY_10K[2024]
    resolution = fetcher.reconcile_statements(
        fetcher.FinancialStatements(income_annual=income_annual),
        form="10-K",
        period_of_report=date(2024, 12, 31),
        dei_label="FY 2024",
        date_label="FY 2024",
        pool=orly_pool(),
        accession=accession,
        as_of=filed,
    )
    rows = {row.concept: row.values for row in resolution.statements.income_annual.rows}
    assert rows["EarningsPerShareDiluted"] == {"FY 2024": 40.66, "FY 2023": 38.47}
    assert "per_share_restated" not in [w.code for w in resolution.warnings]


# -- Line items dropped by the standardized frames (FET-4) ----------------------------------

NVDA_ACC = "0001045810-26-000101"
NVDA_QUARTERS = {
    # label: (start, end, revenue)
    "Q3 2027": (date(2026, 7, 27), date(2026, 10, 25), 115.844e9),
    "Q2 2027": (date(2026, 4, 27), date(2026, 7, 26), 96.221e9),
    "Q1 2027": (date(2026, 1, 26), date(2026, 4, 26), 81.0e9),
    "Q4 2026": (date(2025, 10, 27), date(2026, 1, 25), 68.127e9),
    "Q3 2026": (date(2025, 7, 28), date(2025, 10, 26), 57.006e9),
    "Q2 2026": (date(2025, 4, 28), date(2025, 7, 27), 46.743e9),
    "Q1 2026": (date(2025, 1, 27), date(2025, 4, 27), 44.062e9),
}
#: Capex as filed: year-to-date (3, 6, 9 months); the FY 2026 total is missing on purpose.
NVDA_CAPEX_YTD = {
    (date(2026, 1, 26), date(2026, 4, 26)): 1.757e9,
    (date(2026, 1, 26), date(2026, 7, 26)): 4.434e9,
    (date(2026, 1, 26), date(2026, 10, 25)): 8.856e9,
    (date(2025, 1, 27), date(2025, 4, 27)): 1.227e9,
    (date(2025, 1, 27), date(2025, 7, 27)): 2.596e9,
    (date(2025, 1, 27), date(2025, 10, 26)): 4.232e9,
}


def nvda_pool() -> fetcher.FactPool:
    filed = date(2026, 11, 19)
    records = [
        record("Revenues", revenue, end, start, filed=filed, accession=NVDA_ACC)
        for start, end, revenue in NVDA_QUARTERS.values()
    ]
    records += [
        record(
            "PaymentsToAcquireProductiveAssets", value, end, start, filed=filed, accession=NVDA_ACC
        )
        for (start, end), value in NVDA_CAPEX_YTD.items()
    ]
    # Fiscal-year totals and 9-month revenue place Q4 on the calendar.
    records += [
        record(
            "Revenues",
            215.938e9,
            date(2026, 1, 25),
            date(2025, 1, 27),
            filed=filed,
            accession="0001045810-26-000021",
        ),
        record(
            "Revenues",
            147.811e9,
            date(2025, 10, 26),
            date(2025, 1, 27),
            filed=filed,
            accession=NVDA_ACC,
        ),
        record(
            "DebtSecuritiesCurrent", 20.1e9, date(2026, 10, 25), filed=filed, accession=NVDA_ACC
        ),
    ]
    return fetcher.FactPool(records)


def test_capex_backfilled_from_year_to_date_facts_nvda_like():
    labels = list(NVDA_QUARTERS)
    income = _table(
        "income", "quarterly", labels, {"Revenues": [v for *_, v in NVDA_QUARTERS.values()]}
    )
    ocf = [48.254e9, 24.077e9, 27.414e9, 30.0e9, 23.751e9, 15.365e9, 27.414e9]
    cash_flow = _table(
        "cash_flow", "quarterly", labels, {"NetCashProvidedByUsedInOperatingActivities": ocf}
    )
    balance = _table(
        "balance_sheet",
        "quarterly",
        ["Q3 2027"],
        {"CashAndCashEquivalentsAtCarryingValue": [11.486e9]},
    )
    resolution = fetcher.reconcile_statements(
        fetcher.FinancialStatements(
            income_quarterly=income, cash_flow_quarterly=cash_flow, balance_sheet_quarterly=balance
        ),
        form="10-Q",
        period_of_report=date(2026, 10, 25),
        dei_label="Q3 2027",
        date_label="Q3 2027",
        pool=nvda_pool(),
        accession=NVDA_ACC,
    )
    assert resolution.label == "Q3 2027"
    capex = next(
        row
        for row in resolution.statements.cash_flow_quarterly.rows
        if row.concept == "PaymentsToAcquireProductiveAssets"
    )
    assert capex.label.endswith("(from SEC company facts)")
    assert capex.values["Q3 2027"] == pytest.approx(8.856e9 - 4.434e9)
    assert capex.values["Q2 2027"] == pytest.approx(4.434e9 - 1.757e9)
    assert capex.values["Q1 2027"] == 1.757e9
    assert capex.values["Q3 2026"] == pytest.approx(4.232e9 - 2.596e9)
    assert capex.values["Q4 2026"] is None  # no FY total filed: never 0-filled
    bs = {row.concept: row.values for row in resolution.statements.balance_sheet_quarterly.rows}
    assert bs["DebtSecuritiesCurrent"] == {"Q3 2027": 20.1e9}
    filled = [w for w in resolution.warnings if w.code == "concept_filled_from_facts"]
    assert {w.severity for w in filled} == {"info"}
    assert any("PaymentsToAcquireProductiveAssets (Q3 2027" in w.message for w in filled)
    assert_plain_english(resolution.warnings)

    summary = summarize_statements(resolution.statements, current_period="Q3 2027")
    assert metric(summary, "capex").current == pytest.approx(4.422e9)
    assert metric(summary, "free_cash_flow").current == pytest.approx(48.254e9 - 4.422e9)
    assert metric(summary, "cash_and_st_investments").current == pytest.approx(31.586e9)


def test_bank_revenue_backfilled_jpm_like():
    accession, filed = "0001628280-26-069523", date(2026, 11, 3)
    quarters = {
        "Q3 2026": (date(2026, 7, 1), date(2026, 9, 30), 50.172e9, 15.305e9),
        "Q2 2026": (date(2026, 4, 1), date(2026, 6, 30), 57.347e9, 21.155e9),
        "Q1 2026": (date(2026, 1, 1), date(2026, 3, 31), 46.01e9, 14.643e9),
        "Q3 2025": (date(2025, 7, 1), date(2025, 9, 30), 46.427e9, 14.393e9),
    }
    pool = fetcher.FactPool(
        record(concept, value, end, start, filed=filed, accession=accession)
        for start, end, revenue, net_income in quarters.values()
        for concept, value in (
            ("RevenuesNetOfInterestExpense", revenue),
            ("NetIncomeLoss", net_income),
        )
    )
    labels = ["Q3 2026", "Q2 2026", "Q1 2026", "Q4 2025", "Q3 2025"]
    income = _table(
        "income",
        "quarterly",
        labels,
        {"NetIncomeLoss": [15.305e9, 21.155e9, 14.643e9, 14.005e9, 14.393e9]},
    )
    resolution = fetcher.reconcile_statements(
        fetcher.FinancialStatements(income_quarterly=income),
        form="10-Q",
        period_of_report=date(2026, 9, 30),
        dei_label="Q3 2026",
        date_label="Q3 2026",
        pool=pool,
        accession=accession,
    )
    rows = {row.concept: row.values for row in resolution.statements.income_quarterly.rows}
    assert rows["RevenuesNetOfInterestExpense"] == {
        "Q3 2026": 50.172e9,
        "Q2 2026": 57.347e9,
        "Q1 2026": 46.01e9,
        "Q4 2025": None,  # not reported for exactly that quarter
        "Q3 2025": 46.427e9,
    }
    summary = summarize_statements(resolution.statements, current_period="Q3 2026")
    revenue = metric(summary, "revenue")
    assert (revenue.current, revenue.prior_yoy) == (50.172e9, 46.427e9)


def test_marketable_securities_backfilled_and_blockers_respected_aapl_like():
    accession, filed = "0000320193-26-000026", date(2026, 10, 31)
    years = {
        "FY 2026": (date(2025, 9, 28), date(2026, 9, 26), 478.834e9, 37.0e9, 19.722e9, 7.0e9),
        "FY 2025": (date(2024, 9, 29), date(2025, 9, 27), 416.161e9, 35.934e9, 18.763e9, 7.979e9),
        "FY 2024": (date(2023, 10, 1), date(2024, 9, 28), 391.035e9, 29.943e9, 35.228e9, 9.967e9),
    }
    records = []
    for start, end, revenue, _cash, securities, paper in years.values():
        records += [
            record("Revenues", revenue, end, start, filed=filed, accession=accession),
            record(
                "MarketableSecuritiesCurrent", securities, end, filed=filed, accession=accession
            ),
            record("CommercialPaper", paper, end, filed=filed, accession=accession),
            record("LongTermDebt", 99.0e9, end, filed=filed, accession=accession),
        ]
    labels = list(years)
    income = _table("income", "annual", labels, {"Revenues": [y[2] for y in years.values()]})
    balance = _table(
        "balance_sheet",
        "annual",
        labels,
        {
            "CashAndCashEquivalentsAtCarryingValue": [y[3] for y in years.values()],
            "LongTermDebtNoncurrent": [78.3e9, 78.328e9, 85.75e9],
        },
    )
    resolution = fetcher.reconcile_statements(
        fetcher.FinancialStatements(income_annual=income, balance_sheet_annual=balance),
        form="10-K",
        period_of_report=date(2026, 9, 26),
        dei_label="FY 2026",
        date_label="FY 2026",
        pool=fetcher.FactPool(records),
        accession=accession,
    )
    rows = {row.concept: row.values for row in resolution.statements.balance_sheet_annual.rows}
    assert rows["MarketableSecuritiesCurrent"]["FY 2025"] == 18.763e9
    assert rows["CommercialPaper"]["FY 2026"] == 7.0e9
    assert "LongTermDebt" not in rows  # non-current long-term debt is already provided
    summary = summarize_statements(
        resolution.statements, period_basis="annual", current_period="FY 2026"
    )
    cash = metric(summary, "cash_and_st_investments")
    assert cash.current == pytest.approx(37.0e9 + 19.722e9)
    assert cash.prior_yoy == pytest.approx(35.934e9 + 18.763e9)


# -- Provisional snapshots are re-fetched (FET-5) -------------------------------------------


def test_provisional_statements_are_refetched_after_a_failed_fetch(tmp_path):
    throttled = standard_statements()
    throttled[("income_statement", "quarterly")] = RuntimeError("429 Too Many Requests")
    first = run_fetch(FakeCompany(standard_filings(), throttled), tmp_path)
    assert first.statements.income_quarterly is None
    (failed,) = [w for w in first.warnings if w.code == "statement_fetch_failed"]
    assert failed.message.endswith(fetcher._REFETCH_NOTE)

    log: list[str] = []
    company = FakeCompany(standard_filings(log), standard_statements())
    second = run_fetch(company, tmp_path)
    assert company.calls["income_statement:quarterly"] == 1
    assert second.statements.income_quarterly is not None
    assert "statement_fetch_failed" not in codes(second)
    assert second.current.filing.fiscal_period_label == "Q3 2026"
    assert not [entry for entry in log if entry.startswith("obj:")]  # sections stay cached
    third = run_fetch(
        FakeCompany(standard_filings(forbid_network=True), forbid_statements=True), tmp_path
    )
    assert third.from_cache is True


def test_unverified_label_is_rechecked_on_the_next_run(tmp_path):
    lagging = standard_statements()
    for method in ("income_statement", "cash_flow_statement", "balance_sheet"):
        frame = lagging[(method, "quarterly")]
        lagging[(method, "quarterly")] = frame.drop(columns=["Q3 2026"])
    first = run_fetch(FakeCompany(standard_filings(), lagging), tmp_path)
    assert first.current.filing.fiscal_period_label is None
    assert "fiscal_period_label_unverified" in codes(first)

    second = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert second.current.filing.fiscal_period_label == "Q3 2026"
    assert "fiscal_period_label_unverified" not in codes(second)


def test_provisional_snapshot_is_not_replaced_by_a_worse_one(tmp_path):
    partial = standard_statements()
    partial[("balance_sheet", "annual")] = RuntimeError("503 Service Unavailable")
    first = run_fetch(FakeCompany(standard_filings(), partial), tmp_path)
    assert first.current.filing.fiscal_period_label == "Q3 2026"

    down = {key: RuntimeError("503 Service Unavailable") for key in standard_statements()}
    company = FakeCompany(standard_filings(), down)
    second = run_fetch(company, tmp_path)
    assert company.calls["income_statement:quarterly"] == 1  # it was tried again
    assert second.statements == first.statements
    assert second.current.filing.fiscal_period_label == "Q3 2026"


def test_snapshot_of_an_older_statements_version_is_refetched(tmp_path):
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    path = tmp_path / "cache" / "ACME" / f"{ACC_CURRENT}.json"
    stored = json.loads(path.read_text())
    del stored["analysis"]["statements_version"]  # written before reconciliation existed
    path.write_text(json.dumps(stored), encoding="utf-8")

    log: list[str] = []
    company = FakeCompany(standard_filings(log), standard_statements())
    result = run_fetch(company, tmp_path)
    assert company.calls["income_statement:quarterly"] == 1
    assert result.current.filing.fiscal_period_label == "Q3 2026"
    assert not [entry for entry in log if entry.startswith("obj:")]
    stored = json.loads(path.read_text())
    assert stored["analysis"]["statements_version"] == fetcher.STATEMENTS_VERSION


# -- Comparable labels and the consistency guard (FET-7) ------------------------------------


def test_label_consistency_guard_hd_like():
    current = cand("10-Q", date(2026, 11, 25), hd_accession(2026, 3), date(2026, 11, 1))
    prior_year = cand("10-Q", date(2025, 11, 25), hd_accession(2025, 3), date(2025, 11, 2))
    prior_seq = cand("10-Q", date(2026, 8, 26), hd_accession(2026, 2), date(2026, 8, 2))

    label, warnings = fetcher.check_label_consistency(
        current,
        "Q3 2026",
        [("prior_sequential", prior_seq, "Q2 2026"), ("prior_year", prior_year, "Q3 2026")],
    )
    assert label is None
    (warning,) = warnings
    assert (warning.code, warning.severity) == ("fiscal_period_label_inconsistent", "warning")
    assert hd_accession(2025, 3) in warning.message and hd_accession(2026, 3) in warning.message
    assert "2025-11-02" in warning.message and "the same column as" in warning.message
    assert_plain_english(warnings)

    label, warnings = fetcher.check_label_consistency(
        current, "Q3 2026", [("prior_sequential", prior_seq, "Q4 2026")]
    )
    assert label is None and "a later column than" in warnings[0].message

    assert fetcher.check_label_consistency(
        current,
        "Q3 2026",
        [("prior_sequential", prior_seq, "Q2 2026"), ("prior_year", prior_year, None)],
    ) == ("Q3 2026", [])
    assert fetcher.check_label_consistency(
        current, None, [("prior_year", prior_year, "Q3 2026")]
    ) == (
        None,
        [],
    )


def test_label_for_period_end():
    ends = {
        "Q3 2026": date(2026, 11, 1),
        "Q3 2025": date(2025, 11, 2),
        "FY 2025": date(2026, 2, 1),
    }
    assert fetcher.label_for_period_end(ends, date(2025, 11, 2), annual=False) == "Q3 2025"
    assert fetcher.label_for_period_end(ends, date(2025, 10, 28), annual=False) == "Q3 2025"
    assert fetcher.label_for_period_end(ends, date(2026, 2, 1), annual=True) == "FY 2025"
    assert fetcher.label_for_period_end(ends, date(2026, 2, 1), annual=False) is None
    assert fetcher.label_for_period_end(ends, date(2025, 8, 3), annual=False) is None
    assert fetcher.label_for_period_end(ends, None, annual=False) is None


# -- Periods requested when the analyzed filing is not the newest (MET-3 item 3) -------------


def test_statement_period_counts_for_older_filings():
    candidates = standard_candidates()
    by_accession = {c.accession_number: c for c in candidates}
    newest = by_accession[ACC_CURRENT]
    older_10k = by_accession["0001234567-26-000018"]  # FY 2025; three 10-Qs filed since
    oldest_10k = by_accession["0001234567-25-000012"]  # FY 2024
    count = fetcher.statement_period_counts
    assert count(candidates, newest, quarters=8, years=3) == (8, 3)
    assert count(candidates, older_10k, quarters=8, years=3) == (11, 3)
    # FY 2025 10-K, its 10-K/A (same period) and five 10-Qs are newer than FY 2024.
    assert count(candidates, oldest_10k, quarters=8, years=3) == (14, 4)
    assert count(candidates, oldest_10k, quarters=12, years=6) == (16, 6)  # bounded
    assert count(candidates, oldest_10k, quarters=20, years=8) == (20, 8)  # never below
    undated = cand("10-Q", date(2026, 1, 1), "0001234567-26-000001")
    assert count(candidates, undated, quarters=8, years=3) == (8, 3)


def test_10k_of_an_older_year_requests_more_periods(tmp_path):
    company = FakeCompany(standard_filings(), standard_statements())
    run_fetch(company, tmp_path, form="10-K")
    assert company.periods["income_statement:quarterly"] == 11
    assert company.periods["cash_flow_statement:annual"] == 3


# -- Sum checks and warning hygiene ----------------------------------------------------------


def test_quarterly_annual_mismatch_reported_once_across_statements():
    q_periods = ["Q4 2025", "Q3 2025", "Q2 2025", "Q1 2025"]
    leak = {"ShareBasedCompensation": [486.0, 1200.0, 790.0, 364.0]}  # Q2/Q3 are YTD
    statements = fetcher.FinancialStatements(
        income_quarterly=_table("income", "quarterly", q_periods, leak),
        income_annual=_table("income", "annual", ["FY 2025"], {"ShareBasedCompensation": [1638.0]}),
        cash_flow_quarterly=_table(
            "cash_flow",
            "quarterly",
            q_periods,
            {**leak, "InventoryWriteDown": [0.0, 800.0, 800.0, 0.0]},
        ),
        cash_flow_annual=_table(
            "cash_flow",
            "annual",
            ["FY 2025"],
            {"ShareBasedCompensation": [1638.0], "InventoryWriteDown": [800.0]},
        ),
    )
    income, cash_flow = fetcher.quarterly_sum_warnings(statements)
    assert income.message.startswith("income statement: quarterly values of 1 row(s)")
    assert "ShareBasedCompensation FY 2025" in income.message
    assert cash_flow.message.startswith("cash flow statement: quarterly values of 1 row(s)")
    assert "ShareBasedCompensation" not in cash_flow.message
    assert "InventoryWriteDown FY 2025" in cash_flow.message


def test_fact_readers_skip_dimensional_nil_and_dei_facts():
    company = SimpleNamespace(facts=hd_company_facts())
    records = fetcher.company_fact_records(company)
    assert records and all(r.value != 1.0 for r in records)  # the segment fact is skipped
    xbrl = SimpleNamespace(
        facts=SimpleNamespace(
            get_facts=lambda: [
                *hd_xbrl_rows(2026, 3),
                xbrl_row("NetIncomeLoss", 0.0, date(2026, 11, 1), date(2026, 8, 3), is_nil=True),
            ]
        )
    )
    rows = fetcher.xbrl_fact_records(xbrl, accession="A", filed=date(2026, 11, 25))
    assert {r.concept for r in rows} == {
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "NetIncomeLoss",
        "NetCashProvidedByUsedInOperatingActivities",
        "PaymentsToAcquireProductiveAssets",
        "CashAndCashEquivalentsAtCarryingValue",
    }
    assert all(r.value not in (0.0, 5.0e9, 994e6) for r in rows)
    assert fetcher.company_fact_records(SimpleNamespace()) == []

    class Broken:
        @property
        def facts(self) -> Any:
            raise ConnectionError("company facts unavailable")

    assert fetcher.company_fact_records(Broken()) == []
    broken_xbrl = SimpleNamespace(facts=SimpleNamespace(get_facts=lambda: 1 / 0))
    assert fetcher.xbrl_fact_records(broken_xbrl, accession="A", filed=date(2026, 1, 1)) == []


def test_duplicate_period_columns_note_is_info():
    frame = edgar_frame([("Revenues", "Revenue", {"Q3 2026": 1.0, "Q2 2026": 2.0})], QUARTERS[:2])
    duplicated = pd.concat([frame, frame[["Q2 2026"]]], axis=1)
    _, warnings = statement_table_from_frame(duplicated, statement="income", frequency="quarterly")
    assert [(w.code, w.severity) for w in warnings] == [("statement_duplicate_columns", "info")]
    assert_plain_english(warnings)


def test_inconsistent_comparable_label_unverifies_the_current_label(tmp_path, monkeypatch):
    # Wiring of the FET-7 guard: a comparable mapped to the current column (as the HD
    # prior-year 10-Q was by date) leaves the current label unverified and the snapshot is
    # checked again on the next run.
    original = fetcher._prior_label

    def same_column(run: Any, candidate: FilingCandidate, analysis: Any) -> str | None:
        if candidate.accession_number == ACC_PRIOR_YEAR:
            return "Q3 2026"
        return original(run, candidate, analysis)

    monkeypatch.setattr(fetcher, "_prior_label", same_column)
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.current.filing.fiscal_period_label is None
    assert result.prior_year.filing.fiscal_period_label == "Q3 2026"
    (warning,) = [w for w in result.warnings if w.code == "fiscal_period_label_inconsistent"]
    assert ACC_PRIOR_YEAR in warning.message and "period ended 2025-09-27" in warning.message
    stored = json.loads((tmp_path / "cache" / "ACME" / f"{ACC_CURRENT}.json").read_text())
    assert stored["analysis"]["provisional"] is True


# ---------------------------------------------------------------------------
# Filing selection, release window, transcripts, cache and input errors
# (FET-6, FET-8..FET-12, RPT-3, RPT-4, RPT-6)
# ---------------------------------------------------------------------------

# A UROY-like filer: fiscal year ends April 30; a 10-K/A for FY2026 is filed the day after
# the newer-period 10-Q, and Item 2.02 8-Ks follow every report.
UROY_10Q = "0002143673-26-000220"
UROY_10KA = "0002143673-26-000224"
UROY_10K = "0002143673-26-000120"
UROY_FY_RELEASE = "0002143673-26-000118"
UROY_Q1_RELEASE = "0002143673-26-000160"
UROY_Q2_RELEASE = "0002143673-26-000219"


def uroy_candidates() -> list[FilingCandidate]:
    return [
        cand("10-K/A", date(2026, 12, 9), UROY_10KA, date(2026, 4, 30)),
        cand("8-K", date(2026, 12, 8), UROY_Q2_RELEASE, items=("2.02", "9.01")),
        cand("10-Q", date(2026, 12, 8), UROY_10Q, date(2026, 10, 31)),
        cand("10-Q", date(2026, 9, 14), "0002143673-26-000158", date(2026, 7, 31)),
        cand("8-K", date(2026, 9, 15), UROY_Q1_RELEASE, items=("2.02", "9.01")),
        cand("10-K", date(2026, 7, 28), UROY_10K, date(2026, 4, 30)),
        cand("8-K", date(2026, 7, 27), UROY_FY_RELEASE, items=("2.02", "9.01")),
    ]


def test_current_filing_ranks_by_period_before_filing_date_uroy_like():
    candidates = uroy_candidates()
    # The later-filed 10-K/A is for an older period: the newer 10-Q is analyzed.
    assert select_current_filing(candidates, include_amendments=True).accession_number == (UROY_10Q)
    assert select_current_filing(candidates).accession_number == UROY_10Q
    # For the same period the newest filing wins, so an amendment replaces its original.
    tenk = select_current_filing(candidates, "10-K", include_amendments=True)
    assert tenk.accession_number == UROY_10KA
    assert select_current_filing(candidates, "10-K").accession_number == UROY_10K
    # A filing without a period of report never displaces one that has a period.
    undated = cand("10-Q", date(2027, 1, 5), "0002143673-27-000001", None)
    assert select_current_filing([*candidates, undated]).accession_number == UROY_10Q
    assert select_current_filing([undated]) == undated


def test_original_filing_of_an_amendment():
    candidates = uroy_candidates()
    amendment = next(c for c in candidates if c.accession_number == UROY_10KA)
    assert fetcher.original_filing(candidates, amendment).accession_number == UROY_10K
    original = next(c for c in candidates if c.accession_number == UROY_10K)
    assert fetcher.original_filing(candidates, original) is None
    assert fetcher.original_filing([amendment], amendment) is None


def test_earnings_release_for_an_amendment_is_anchored_to_the_original():
    candidates = uroy_candidates()
    amendment = next(c for c in candidates if c.accession_number == UROY_10KA)
    original = next(c for c in candidates if c.accession_number == UROY_10K)
    # Not the Q1/Q2 releases filed after the original 10-K's window.
    assert fetcher.earnings_release_window(amendment, original=original) == (
        date(2026, 4, 30),
        date(2026, 8, 7),
    )
    release = select_earnings_release(candidates, amendment)
    assert release.accession_number == UROY_FY_RELEASE
    # Original not on file: the first release within 100 days of the period end.
    without_original = [c for c in candidates if c.accession_number != UROY_10K]
    assert fetcher.earnings_release_window(amendment) == (date(2026, 4, 30), date(2026, 8, 8))
    release = select_earnings_release(without_original, amendment)
    assert release.accession_number == UROY_FY_RELEASE
    # An amendment without a period of report falls back to its own filing date.
    undated = cand("10-Q/A", date(2026, 12, 10), "0002143673-26-000230", None)
    release = select_earnings_release([*candidates, undated], undated)
    assert release.accession_number == UROY_Q2_RELEASE
    # Originals are unchanged: the newest 10-Q still gets the release filed with it.
    current = select_current_filing(candidates)
    assert select_earnings_release(candidates, current).accession_number == UROY_Q2_RELEASE


def uroy_filings(*, amendment_sections: dict[str, str] | None = None) -> list[FakeFiling]:
    def filing(form: str, filed: date, accession: str, period: str | None = None, **kw: Any):
        return FakeFiling(form, filed, accession, period, **kw)

    release = [FakeAttachment("EX-99.1", "Results for the fiscal year 2026.")]
    return [
        filing(
            "10-K/A",
            date(2026, 12, 9),
            UROY_10KA,
            "2026-04-30",
            sections=amendment_sections,
        ),
        filing("8-K", date(2026, 12, 8), UROY_Q2_RELEASE, items="2.02,9.01", attachments=release),
        filing("10-Q", date(2026, 12, 8), UROY_10Q, "2026-10-31"),
        filing("8-K", date(2026, 9, 15), UROY_Q1_RELEASE, items="2.02,9.01", attachments=release),
        filing("10-Q", date(2026, 9, 14), "0002143673-26-000158", "2026-07-31"),
        filing("10-K", date(2026, 7, 28), UROY_10K, "2026-04-30"),
        filing("8-K", date(2026, 7, 27), UROY_FY_RELEASE, items="2.02,9.01", attachments=release),
        filing("10-K", date(2025, 7, 29), "0002143673-25-000110", "2025-04-30"),
    ]


def test_include_amendments_analyzes_the_newer_10q_uroy_like(tmp_path):
    company = FakeCompany(uroy_filings(), standard_statements())
    result = run_fetch(company, tmp_path, include_amendments=True)
    assert result.current.filing.accession_number == UROY_10Q
    assert result.earnings_release.filing.accession_number == UROY_Q2_RELEASE
    assert "current_filing_is_amendment" not in codes(result)


def test_part_iii_amendment_falls_back_to_the_original(tmp_path):
    log: list[str] = []
    filings = uroy_filings(amendment_sections={})
    for f in filings:
        f.network_log = log
    company = FakeCompany(filings, standard_statements())
    result = run_fetch(company, tmp_path, form="10-K", include_amendments=True)
    assert (result.form, result.current.filing.accession_number) == ("10-K", UROY_10K)
    assert result.current.sections  # the original's narrative is analyzed
    (warning,) = [w for w in result.warnings if w.code == "amendment_partial"]
    assert warning.severity == "warning"
    assert "10-K/A filed 2026-12-09 (period ended 2026-04-30)" in warning.message
    assert "original 10-K filed 2026-07-28 is analyzed instead" in warning.message
    assert "no_sections_extracted" not in codes(result)  # the amendment is not analyzed
    assert "current_filing_is_amendment" not in codes(result)
    assert result.earnings_release.filing.accession_number == UROY_FY_RELEASE
    assert result.prior_sequential.filing.accession_number == "0002143673-25-000110"
    assert log.count(f"obj:{UROY_10KA}") == 1

    # The next run decides from the cached (empty) amendment sections: no download.
    rerun_log: list[str] = []
    rerun = uroy_filings(amendment_sections={})
    for f in rerun:
        f.network_log = rerun_log
    again = run_fetch(
        FakeCompany(rerun, standard_statements()), tmp_path, form="10-K", include_amendments=True
    )
    assert again.current.filing.accession_number == UROY_10K
    assert "amendment_partial" in codes(again)
    assert not [hit for hit in rerun_log if hit.startswith("obj:")]


def test_amendment_repeating_some_sections_is_kept_with_a_warning(tmp_path):
    filings = uroy_filings(amendment_sections={SECTION_MDNA: "Restated MD&A text."})
    company = FakeCompany(filings, standard_statements())
    result = run_fetch(company, tmp_path, form="10-K", include_amendments=True)
    assert result.current.filing.accession_number == UROY_10KA
    assert result.current.sections == {SECTION_MDNA: "Restated MD&A text."}
    (warning,) = [w for w in result.warnings if w.code == "amendment_partial"]
    assert "has no Risk Factors text that could be extracted" in warning.message
    assert "covers MD&A only" in warning.message
    notes = [w for w in result.warnings if w.code == "current_filing_is_amendment"]
    assert [w.severity for w in notes] == ["info"]
    # The 8-K window is anchored to the original 10-K, not to the late amendment.
    assert result.earnings_release.filing.accession_number == UROY_FY_RELEASE
    assert company.filings[0].network_log.count(f"obj:{UROY_10KA}") == 1  # extracted once


# -- FET-8: a fiscal-Q1 10-Q is compared with the Q3 10-Q two quarters back ------------

MSFT_Q1 = "0000789019-26-000150"
MSFT_10K = "0000789019-26-000110"
MSFT_Q3 = "0000789019-26-000070"


def msft_filings() -> list[FakeFiling]:
    return [
        FakeFiling("10-Q", date(2026, 10, 28), MSFT_Q1, "2026-09-30"),
        FakeFiling("10-K", date(2026, 7, 30), MSFT_10K, "2026-06-30"),
        FakeFiling("10-Q", date(2026, 4, 29), MSFT_Q3, "2026-03-31"),
        FakeFiling("10-Q", date(2026, 1, 28), "0000789019-26-000020", "2025-12-31"),
        FakeFiling("10-Q", date(2025, 10, 29), "0000789019-25-000140", "2025-09-30"),
    ]


def test_annual_report_between_quarters():
    candidates = candidates_from_filings(FakeFilings(msft_filings()))
    current, tenk, q3 = candidates[0], candidates[1], candidates[2]
    assert fetcher.annual_report_between(candidates, current, q3) == tenk
    assert fetcher.annual_report_between(candidates, q3, candidates[3]) is None  # Q3 vs Q2
    assert fetcher.annual_report_between(candidates, tenk, q3) is None  # only for 10-Qs
    assert fetcher.annual_report_between(candidates, current, None) is None


def test_fiscal_q1_sequential_diff_notes_the_annual_report_msft_like(tmp_path):
    result = run_fetch(FakeCompany(msft_filings(), standard_statements()), tmp_path)
    assert result.prior_sequential.filing.accession_number == MSFT_Q3
    (note,) = [w for w in result.warnings if w.code == "sequential_spans_annual_report"]
    assert note.severity == "info"
    assert "period ended 2026-03-31" in note.message
    assert "(10-K, period ended 2026-06-30)" in note.message
    assert "two quarters back" in note.message
    assert_plain_english([note])
    # Computed on every run (not stored in the snapshot), so re-runs carry it too.
    again = run_fetch(FakeCompany(msft_filings(), standard_statements()), tmp_path)
    assert "sequential_spans_annual_report" in codes(again)


def test_ordinary_sequential_diff_has_no_annual_report_note(tmp_path):
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert "sequential_spans_annual_report" not in codes(result)


# -- FET-9: a transient exhibit failure is never cached ---------------------------------


def test_transient_exhibit_failure_not_cached_permanently(tmp_path):
    failing = standard_filings()
    failing[2]._attachments = [FakeAttachment("EX-99.1", ConnectionError("Connection reset"))]
    failing[2]._body_text = "Item 2.02 Results of Operations and Financial Condition."
    first = run_fetch(FakeCompany(failing, standard_statements()), tmp_path)
    assert first.earnings_release.exhibit is None
    assert first.earnings_release.text.startswith("Item 2.02")
    (failed,) = [w for w in first.warnings if w.code == "earnings_release_exhibit_failed"]
    assert failed.message == (
        f"8-K {ACC_EARNINGS_8K}: the press-release exhibit EX-99.1 could not be downloaded "
        "(Connection reset); it is retried on the next run."
    )
    assert not (tmp_path / "cache" / "ACME" / f"{ACC_EARNINGS_8K}.json").exists()

    second = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert second.earnings_release.exhibit == "EX-99.1"
    assert PRESS_RELEASE in second.earnings_release.text
    assert "earnings_release_exhibit_failed" not in codes(second)
    third = run_fetch(
        FakeCompany(standard_filings(forbid_network=True), forbid_statements=True), tmp_path
    )
    assert third.from_cache is True
    assert third.earnings_release.exhibit == "EX-99.1"


def test_cached_release_from_a_failed_download_is_retried(tmp_path):
    # Entries written by older versions after a failed exhibit download are not trusted.
    run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    path = tmp_path / "cache" / "ACME" / f"{ACC_EARNINGS_8K}.json"
    stored = json.loads(path.read_text())
    stored["earnings_release"].update(exhibit=None, text="Item 2.02 See Exhibit 99.1.")
    stored["warnings"] = [
        {
            "source": "fetcher",
            "code": "earnings_release_exhibit_failed",
            "message": "8-K: could not read EX-99.1",
            "severity": "warning",
        }
    ]
    path.write_text(json.dumps(stored), encoding="utf-8")
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.earnings_release.exhibit == "EX-99.1"
    assert result.earnings_release.text == PRESS_RELEASE


def test_8k_without_any_exhibit_is_cached_with_its_body(tmp_path):
    filings = standard_filings()
    filings[2]._attachments = [FakeAttachment("8-K", "cover")]
    filings[2]._body_text = "ACME reported revenue of $13.4 billion in the body of the 8-K."
    first = run_fetch(FakeCompany(filings, standard_statements()), tmp_path)
    assert first.earnings_release.exhibit is None
    offline = standard_filings(forbid_network=True)
    again = run_fetch(FakeCompany(offline, forbid_statements=True), tmp_path)
    assert again.from_cache is True
    assert again.earnings_release.text == first.earnings_release.text


# -- FET-10: possibly stale auto-discovered transcripts ---------------------------------


@pytest.mark.parametrize(
    ("name", "quarters", "years"),
    [
        ("ACME_Q2_2026_call.txt", {2}, {2026}),
        ("2026-Q3-call.md", {3}, {2026}),
        ("q3fy26.txt", {3}, {2026}),
        ("MSFT_FY27_Q1.txt", {1}, {2027}),
        ("3Q26 earnings call.md", {3}, {2026}),
        ("third-quarter-2026.md", {3}, {2026}),
        ("ACME_Q4_2025_2026-02-03.txt", {4}, {2025, 2026}),
        ("call.txt", set(), set()),
    ],
)
def test_transcript_period_hints(name, quarters, years):
    assert fetcher.transcript_period_hints(name) == (quarters, years)


def test_transcript_staleness_rules():
    kwargs = dict(period_of_report=date(2026, 9, 26), fiscal_label="Q3 2026")
    after = date(2026, 11, 4)
    assert fetcher.transcript_staleness("ACME_Q3_2026.txt", modified=after, **kwargs) == []
    assert fetcher.transcript_staleness("call.txt", modified=after, **kwargs) == []
    assert fetcher.transcript_staleness("ACME_Q2_2026.txt", modified=after, **kwargs) == [
        "its file name refers to Q2"
    ]
    assert fetcher.transcript_staleness("ACME_Q3_2025.txt", modified=after, **kwargs) == [
        "its file name refers to 2025"
    ]
    assert fetcher.transcript_staleness("call.txt", modified=date(2026, 8, 6), **kwargs) == [
        "it was last modified on 2026-08-06, before that period ended"
    ]
    # Calendar-year names for a non-calendar fiscal year are accepted (MSFT Q1 FY2027).
    msft = dict(period_of_report=date(2026, 9, 30), fiscal_label="Q1 2027")
    assert fetcher.transcript_staleness("MSFT_Q1_2026.txt", modified=after, **msft) == []
    # The Q4 call belongs to the 10-K, also when named after the call date's year.
    annual = dict(period_of_report=date(2025, 12, 27), fiscal_label="FY 2025")
    assert (
        fetcher.transcript_staleness(
            "ACME_Q4_2025.txt", modified=date(2026, 2, 4), filing_date=date(2026, 2, 4), **annual
        )
        == []
    )


def test_stale_auto_discovered_transcript_is_flagged(tmp_path):
    q2_call = int(datetime_to_ts(date(2026, 8, 6)))
    path = _write(
        tmp_path / "transcripts" / "ACME" / "ACME_Q2_2026_call.txt",
        "For the third quarter we expect revenue of about $10 billion.",
        q2_call,
    )
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.transcript.source == "auto_discovered"  # still attached, but flagged
    (warning,) = [w for w in result.warnings if w.code == "transcript_possibly_stale"]
    assert warning.severity == "warning"
    assert str(path) in warning.message
    assert "Q3 2026 10-Q (period ended 2026-09-26)" in warning.message
    assert "its file name refers to Q2" in warning.message
    assert "last modified on 2026-08-06" in warning.message
    assert "--transcript PATH" in warning.message


def test_matching_auto_discovered_transcript_is_not_flagged(tmp_path):
    _write(
        tmp_path / "transcripts" / "ACME" / "ACME_Q3_2026.txt",
        "Q3 call",
        int(datetime_to_ts(date(2026, 11, 4))),
    )
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.transcript is not None
    assert "transcript_possibly_stale" not in codes(result)
    # An explicit --transcript is the user's choice: never second-guessed.
    old = _write(tmp_path / "old_Q2_2026.txt", "old", int(datetime_to_ts(date(2026, 8, 6))))
    explicit = run_fetch(
        FakeCompany(standard_filings(), standard_statements()), tmp_path, transcript_path=old
    )
    assert "transcript_possibly_stale" not in codes(explicit)


# -- FET-11 / RPT-3: unusable transcripts and malformed tickers are input errors -------


def test_explicit_pdf_transcript_is_rejected(tmp_path):
    pdf = _write(tmp_path / "call.pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj", 1_800_000_000)
    with pytest.raises(fetcher.InputError, match=r"plain-text \.txt or \.md file") as info:
        load_transcript("ACME", explicit_path=pdf)
    assert "`pdftotext call.pdf call.txt`" in str(info.value)
    docx = _write(tmp_path / "call.docx", b"PK\x03\x04 word/document.xml", 1_800_000_000)
    with pytest.raises(fetcher.InputError, match=r"is a \.docx file"):
        load_transcript("ACME", explicit_path=docx)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"\x7fELF\x02\x01\x01\x00" + bytes(range(256)) * 10, "program file"),
        (b"Operator: hello\x00\x00\x01\x02 binary tail", "binary data"),
        (b"%PDF-1.4 renamed to .txt", "PDF document"),
        (bytes(range(128, 256)) * 20, "binary data"),
    ],
)
def test_explicit_binary_transcript_is_rejected(tmp_path, raw, reason):
    path = _write(tmp_path / "call.txt", raw, 1_800_000_000)
    with pytest.raises(fetcher.InputError, match=reason):
        load_transcript("ACME", explicit_path=path)


def test_explicit_transcript_errors_are_input_errors(tmp_path):
    with pytest.raises(fetcher.InputError, match="not found"):
        load_transcript("ACME", explicit_path=tmp_path / "missing.txt")
    empty = _write(tmp_path / "empty.md", "  \n", 1_000_000_000)
    with pytest.raises(fetcher.InputError, match="empty"):
        load_transcript("ACME", explicit_path=empty)
    (tmp_path / "folder.txt").mkdir()
    with pytest.raises(fetcher.InputError, match="not a file"):
        load_transcript("ACME", explicit_path=tmp_path / "folder.txt")


def test_plain_text_transcripts_with_odd_bytes_still_load(tmp_path):
    # A UTF-8 transcript with a few stray Windows-1252 quotes is not "binary".
    raw = "CEO: we\u2019re seeing strong demand.\n".encode() * 50 + b"Analyst: it\x92s great.\n"
    path = _write(tmp_path / "call.md", raw, 1_800_000_000)
    transcript = load_transcript("ACME", explicit_path=path)
    assert transcript.text.endswith("Analyst: it�s great.\n")
    utf16 = _write(tmp_path / "notepad.txt", "Operator: welcome.".encode("utf-16"), 1_800_000_000)
    assert load_transcript("ACME", explicit_path=utf16).text == "Operator: welcome."


def test_auto_discovery_skips_binary_files(tmp_path):
    base = tmp_path / "transcripts" / "ACME"
    older = _write(base / "q3-call.md", "Operator: welcome to the Q3 call", 1_800_000_000)
    _write(base / "q3-call-renamed-pdf.txt", b"%PDF-1.7 binary", 1_900_000_000)
    assert find_latest_transcript(tmp_path / "transcripts", "ACME") == older
    transcript = load_transcript("ACME", transcripts_dir=tmp_path / "transcripts")
    assert transcript.path == str(older)


def test_newer_binary_transcript_is_reported_when_an_older_one_is_used(tmp_path):
    base = tmp_path / "transcripts" / "ACME"
    q3 = int(datetime_to_ts(date(2026, 11, 5)))
    _write(base / "ACME_Q3_2026_call.txt", b"%PDF-1.7 binary", q3)
    old = _write(base / "ACME_Q2_2026_call.txt", "Q2 call", int(datetime_to_ts(date(2026, 8, 6))))
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.transcript.path == str(old)
    (skipped,) = [w for w in result.warnings if w.code == "transcript_unusable"]
    assert "ACME_Q3_2026_call.txt (it is a PDF document)" in skipped.message
    assert "the older ACME_Q2_2026_call.txt is used instead" in skipped.message
    assert "transcript_possibly_stale" in codes(result)


def test_only_binary_transcripts_give_an_unusable_warning(tmp_path):
    _write(tmp_path / "transcripts" / "ACME" / "call.txt", b"%PDF-1.7 binary", 1_900_000_000)
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    assert result.transcript is None
    (warning,) = [w for w in result.warnings if w.code == "transcript_unusable"]
    assert warning.severity == "warning"
    assert "call.txt (it is a PDF document)" in warning.message
    assert "transcript_not_found" not in codes(result)


def test_missing_transcript_is_an_info_note(tmp_path):
    result = run_fetch(FakeCompany(standard_filings(), standard_statements()), tmp_path)
    (note,) = [w for w in result.warnings if w.code == "transcript_not_found"]
    assert note.severity == "info"


def test_bad_explicit_transcript_is_an_input_error_before_network(tmp_path):
    def never(ticker: str) -> Any:
        raise AssertionError("must not be called")

    pdf = _write(tmp_path / "call.pdf", b"%PDF-1.7", 1_800_000_000)
    for bad in (tmp_path / "missing.md", pdf):
        with pytest.raises(fetcher.InputError):
            fetch_analysis_inputs(
                "ACME", company_factory=never, transcript_path=bad, cache_dir=tmp_path / "c"
            )


@pytest.mark.parametrize("bad", ["AM D", "", "  ", "../etc", "WAYTOOLONGTICKER", "$AMD"])
def test_malformed_ticker_is_an_input_error(tmp_path, bad):
    def never(ticker: str) -> Any:
        raise AssertionError("must not be called")

    with pytest.raises(fetcher.InputError, match="Invalid ticker") as info:
        fetch_analysis_inputs(bad, company_factory=never)
    assert isinstance(info.value, FetchError)  # existing FetchError handlers still apply
    assert "'" not in str(info.value)  # no Python repr quoting


def test_foreign_private_issuer_gets_a_clear_message(tmp_path):
    filings = [
        FakeFiling("6-K", date(2026, 11, 13), "0001046179-26-000201"),
        FakeFiling("20-F", date(2026, 4, 16), "0001046179-26-000077", "2025-12-31"),
        FakeFiling("6-K", date(2026, 10, 16), "0001046179-26-000180"),
    ]
    company = FakeCompany(filings, standard_statements(), name="TAIWAN SEMICONDUCTOR")
    with pytest.raises(FetchError, match="foreign private issuer") as info:
        run_fetch(company, tmp_path)
    assert not isinstance(info.value, fetcher.InputError)
    assert "20-F, 6-K reports instead of 10-Q/10-K" in str(info.value)
    # A foreign issuer that files 10-Ks but no 10-Qs is pointed at --form 10-K.
    tenk = FakeFiling("10-K", date(2026, 3, 2), "0001046179-26-000050", "2025-12-31")
    with pytest.raises(FetchError, match="use --form 10-K"):
        run_fetch(FakeCompany([*filings, tenk]), tmp_path, form="10-Q")


# -- FET-12: the .env.example placeholder identity is rejected ---------------------------


@pytest.mark.parametrize(
    "value",
    [
        "Jane Analyst jane.analyst@example.com",
        "  Jane Analyst JANE.ANALYST@EXAMPLE.COM ",
        "Your Name your.email@example.com",
    ],
)
def test_placeholder_identity_is_rejected(value, registered):
    with pytest.raises(EdgarIdentityError, match="placeholder"):
        configure_identity(value)
    assert registered == []


def test_harness_style_identity_is_accepted(registered):
    identity = "EarningsAnalyzer research-bot@example.com"
    assert fetcher.validate_identity(identity) == identity


def test_env_example_ships_no_usable_identity(monkeypatch, tmp_path, registered):
    template = Path(__file__).resolve().parents[1] / ".env.example"
    values = read_env_file(template)
    assert values.get("EDGAR_IDENTITY", "") == ""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(EdgarIdentityError, match="blank"):
        configure_identity(env_file=template)


# -- RPT-4 / RPT-6: cache problems and Windows-safe cache folders ------------------------


def test_unwritable_cache_gives_one_plain_info_note(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("a file where the cache folder should be", encoding="utf-8")
    result = run_fetch(
        FakeCompany(standard_filings(), standard_statements()), tmp_path, cache_dir=blocker
    )
    cache_notes = [w for w in result.warnings if w.code.startswith("cache")]
    assert [(w.code, w.severity) for w in cache_notes] == [("cache_problems", "info")]
    message = cache_notes[0].message
    assert "4 cache files could not be written (not a directory)" in message
    assert "Errno" not in message and "Error" not in message
    assert result.current.sections  # the analysis itself is unaffected


def test_cache_folder_name_is_windows_safe(tmp_path):
    company = FakeCompany(standard_filings(), standard_statements())
    fetch_analysis_inputs(
        "con",
        company_factory=lambda _ticker: company,
        cache_dir=tmp_path / "cache",
        transcripts_dir=tmp_path / "t",
    )
    assert (tmp_path / "cache" / "_CON" / f"{ACC_CURRENT}.json").is_file()
    assert not (tmp_path / "cache" / "CON").exists()


# -- Warning severity policy --------------------------------------------------------------


def test_failure_heavy_run_warnings_are_plain_english_with_policy_severities(tmp_path):
    filings = [f for f in standard_filings() if f.form != "8-K"]
    statements = standard_statements()
    statements[("income_statement", "quarterly")] = ConnectionError("Max retries exceeded")

    def broken_obj() -> Any:
        raise KeyError("Item 1A")

    filings[1].obj = broken_obj  # type: ignore[method-assign]
    result = run_fetch(FakeCompany(filings, statements), tmp_path)
    assert filings[1].accession_no == ACC_PRIOR_SEQ
    assert_plain_english(result.warnings)
    for warning in result.warnings:
        assert "Error:" not in warning.message, warning.message
    severities = {w.code: w.severity for w in result.warnings}
    assert severities["transcript_not_found"] == "info"
    assert severities["earnings_release_not_found"] == "warning"
    assert severities["filing_parse_failed"] == "warning"
    assert severities["statement_fetch_failed"] == "warning"
