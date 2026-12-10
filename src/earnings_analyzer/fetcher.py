"""SEC EDGAR ingestion and local caching (Workstream A).

Public API (signatures are locked; other modules depend on them):

* ``configure_identity`` — read ``EDGAR_IDENTITY`` and call ``edgar.set_identity``.
* ``fetch_analysis_inputs`` — everything one analysis run needs, as a ``FetchResult``.
* ``load_transcript`` — optional local earnings-call transcript.

Narrative sections are extracted with ``diff_engine.extract_sections(report, form)`` where
``report`` is the edgartools ``TenQ``/``TenK`` object (``filing.obj()``); the fetcher caches
the returned raw section text inside ``FilingSections``.

Design notes:

* Filing selection (current filing, prior comparables, earnings-release 8-K) is done by pure
  ``select_*`` helpers over :class:`FilingCandidate` records, so it is unit-testable without
  edgartools. Candidates are built from the cheap submissions metadata (``report_date``,
  ``items``, ``primary_document``), never from properties that download the filing.
* Cache layout: ``{cache_dir}/{TICKER}/{accession_number}.json``, one file per accession.
  10-Q/10-K files hold ``FilingSections``; the *current* filing's file also holds the
  statements snapshot, the fiscal-period label and the selected comparable accessions, so a
  re-run needs nothing from SEC except the filing-list lookup. 8-K files hold the
  ``EarningsRelease``. Corrupt or version-mismatched files are ignored (warning + refetch);
  writes are atomic (temp file + ``os.replace``).
* Nothing here prints. Non-fatal problems become ``AnalysisWarning`` entries (also logged at
  INFO level); only user-actionable fatal problems raise ``FetchError``/``EdgarIdentityError``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from earnings_analyzer import diff_engine
from earnings_analyzer.models import (
    SCHEMA_VERSION,
    SEC_URL_PREFIX,
    AnalysisWarning,
    EarningsRelease,
    FetchResult,
    FilingRef,
    FilingSections,
    FinancialStatements,
    FormChoice,
    StatementKind,
    StatementTable,
    Transcript,
    is_period_label,
)

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_TRANSCRIPTS_DIR = Path("data/transcripts")
EDGAR_IDENTITY_ENV = "EDGAR_IDENTITY"

#: Bump when the on-disk cache layout changes; older files are then ignored and refetched.
CACHE_FORMAT = "earnings-analyzer/fetcher-cache"
CACHE_VERSION = 1

EARNINGS_RELEASE_MAX_CHARS = 60_000
TRANSCRIPT_MAX_CHARS = 120_000
#: Tolerance around "same period one year earlier" (52/53-week fiscal calendars drift).
PRIOR_YEAR_WINDOW_DAYS = 20
#: The earnings 8-K may be filed a few days after the 10-Q/10-K.
EARNINGS_RELEASE_LOOKAHEAD_DAYS = 10
#: Window start when the current filing has no period of report.
EARNINGS_RELEASE_FALLBACK_LOOKBACK_DAYS = 100
#: Gaps (days between periods of report) above which the sequential comparable is unusual.
MAX_SEQUENTIAL_GAP_DAYS = {"10-Q": 200, "10-K": 400}
TRANSCRIPT_SUFFIXES = (".txt", ".md")
PRESS_RELEASE_EXHIBIT_TYPES = ("EX-99.1", "EX-99.01", "EX-99")
PERIODIC_FORMS = ("10-Q", "10-K")
EIGHT_K = "8-K"

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")
_ITEM_RE = re.compile(r"\d{1,2}\.\d{2}")
_SAFE_DOCUMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*$")
_PER_SHARE_OR_COUNT_RE = re.compile(
    r"PerShare|Per(?:Basic|Diluted)Share|SharesOutstanding|NumberOf\w*Shares|SharesIssued"
)

CompanyFactory = Callable[[str], Any]


class EdgarIdentityError(RuntimeError):
    """``EDGAR_IDENTITY`` is missing or malformed; the message tells the user how to fix it."""


class FetchError(RuntimeError):
    """A fatal, user-actionable fetch problem (unknown ticker, no 10-Q/10-K on file, ...)."""


class InputError(FetchError):
    """Invalid user input (malformed ticker, unusable transcript file, ...): CLI exit code 2."""


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``.env`` file: ``KEY=VALUE`` lines, ``#`` comments, optional ``export``
    prefix, surrounding single/double quotes stripped. Missing/unreadable file -> ``{}``."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        else:
            # Unquoted values may carry an inline comment: KEY=value  # comment
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        values[key] = value
    return values


def _identity_error(reason: str) -> EdgarIdentityError:
    return EdgarIdentityError(
        f"SEC EDGAR identity problem: {reason}\n"
        "\n"
        "The SEC requires every automated EDGAR client to identify itself with a name and a\n"
        "contact email address (sent in the User-Agent header); requests without one are\n"
        "rejected or throttled. See https://www.sec.gov/os/accessing-edgar-data\n"
        "\n"
        "Fix it with either:\n"
        '  1. export EDGAR_IDENTITY="Your Name your.email@example.com"\n'
        "  2. cp .env.example .env   # then edit the EDGAR_IDENTITY line in .env\n"
        "     (.env is read from the current working directory and is gitignored)"
    )


def validate_identity(identity: str | None) -> str:
    """Return the stripped identity or raise ``EdgarIdentityError`` (unset/blank/no email)."""
    if identity is None:
        raise _identity_error(f"{EDGAR_IDENTITY_ENV} is not set.")
    cleaned = identity.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise _identity_error(f"{EDGAR_IDENTITY_ENV} is set but blank.")
    if not _EMAIL_RE.search(cleaned):
        raise _identity_error(
            f"{EDGAR_IDENTITY_ENV}={cleaned!r} does not contain an email address."
        )
    return cleaned


def _register_identity(identity: str) -> None:
    """Hand the identity to edgartools (seam for tests)."""
    import edgar

    edgar.set_identity(identity)


def _quiet_edgar_output() -> None:
    """Keep edgartools from writing warnings to stderr unless the app configured its logger."""
    edgar_logger = logging.getLogger("edgar")
    if edgar_logger.level == logging.NOTSET:
        edgar_logger.setLevel(logging.ERROR)


def configure_identity(identity: str | None = None, *, env_file: Path | None = None) -> str:
    """Resolve the SEC identity (argument, else ``$EDGAR_IDENTITY``) and register it.

    When neither is given, an ``EDGAR_IDENTITY=...`` line in ``env_file`` (default: ``.env``
    in the current working directory) is used; an already-set environment variable is never
    overridden by the file.

    Raises ``EdgarIdentityError`` with an actionable message when unset/blank or when it does
    not contain an email address. Returns the identity string that was set.
    """
    resolved = identity
    if resolved is None:
        resolved = os.environ.get(EDGAR_IDENTITY_ENV)
    if resolved is None:
        dotenv_path = env_file if env_file is not None else Path.cwd() / ".env"
        resolved = read_env_file(dotenv_path).get(EDGAR_IDENTITY_ENV)
        if resolved is not None:
            logger.debug("Using %s from %s", EDGAR_IDENTITY_ENV, dotenv_path)
    cleaned = validate_identity(resolved)
    _quiet_edgar_output()
    _register_identity(cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# Filing candidates and pure selection helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilingCandidate:
    """Submissions-metadata view of one filing (cheap; never triggers a download).

    ``handle`` is the underlying edgartools filing object (``None`` in tests).
    """

    form: str
    filing_date: date
    accession_number: str
    period_of_report: date | None = None
    primary_document: str | None = None
    items: tuple[str, ...] = ()
    cik: int | None = None
    company_name: str | None = None
    handle: Any = field(default=None, compare=False, repr=False, hash=False)

    @property
    def base_form(self) -> str:
        return self.form.removesuffix("/A")

    @property
    def is_amendment(self) -> bool:
        return self.form.endswith("/A")


def _as_date(value: Any) -> date | None:
    """``date``/``datetime``/ISO string -> ``date``; anything blank or invalid -> ``None``."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def parse_items(raw: Any) -> tuple[str, ...]:
    """``"2.02,7.01,9.01"`` (or ``["Item 2.02", ...]``) -> ``("2.02", "7.01", "9.01")``."""
    if raw is None:
        return ()
    text = raw if isinstance(raw, str) else ",".join(str(x) for x in raw)
    seen: dict[str, None] = {}
    for item in _ITEM_RE.findall(text):
        seen.setdefault(item, None)
    return tuple(seen)


def candidate_from_filing(filing: Any) -> FilingCandidate | None:
    """Build a candidate from an edgartools ``EntityFiling`` (or a compatible fake)."""
    accession = getattr(filing, "accession_no", None) or getattr(filing, "accession_number", None)
    filing_date = _as_date(getattr(filing, "filing_date", None))
    form = getattr(filing, "form", None)
    if not accession or filing_date is None or not form:
        return None
    cik = getattr(filing, "cik", None)
    try:
        cik_int = int(cik) if cik is not None else None
    except (TypeError, ValueError):
        cik_int = None
    primary = getattr(filing, "primary_document", None)
    company = getattr(filing, "company", None)
    return FilingCandidate(
        form=str(form).strip().upper(),
        filing_date=filing_date,
        accession_number=str(accession).strip(),
        # EntityFiling.report_date comes from the submissions JSON; Filing.period_of_report
        # would download the filing, so it is deliberately not used here.
        period_of_report=_as_date(getattr(filing, "report_date", None)),
        primary_document=str(primary).strip() if primary else None,
        items=parse_items(getattr(filing, "items", None)),
        cik=cik_int,
        company_name=str(company) if company else None,
        handle=filing,
    )


def candidates_from_filings(filings: Any) -> list[FilingCandidate]:
    """Convert an edgartools ``EntityFilings`` (indexable, sized) into candidates."""
    if filings is None:
        return []
    out: list[FilingCandidate] = []
    for i in range(len(filings)):
        candidate = candidate_from_filing(filings[i])
        if candidate is not None:
            out.append(candidate)
    return out


def _allowed_forms(base_forms: Iterable[str], include_amendments: bool) -> set[str]:
    forms = set(base_forms)
    if include_amendments:
        forms |= {f"{f}/A" for f in forms}
    return forms


def _form_bases(form: str) -> tuple[str, ...]:
    if form == "auto":
        return PERIODIC_FORMS
    if form in PERIODIC_FORMS:
        return (form,)
    raise ValueError(f"form must be 'auto', '10-Q' or '10-K', got {form!r}")


def select_current_filing(
    candidates: Iterable[FilingCandidate],
    form: FormChoice = "auto",
    *,
    include_amendments: bool = False,
) -> FilingCandidate | None:
    """Newest (by filing date) 10-Q/10-K matching ``form``; amendments only if requested."""
    allowed = _allowed_forms(_form_bases(form), include_amendments)
    pool = [c for c in candidates if c.form in allowed]
    return max(pool, key=lambda c: (c.filing_date, c.accession_number), default=None)


def _comparable_pool(
    candidates: Iterable[FilingCandidate], current: FilingCandidate, include_amendments: bool
) -> list[FilingCandidate]:
    allowed = _allowed_forms([current.base_form], include_amendments)
    return [
        c
        for c in candidates
        if c.form in allowed and c.accession_number != current.accession_number
    ]


def select_prior_sequential(
    candidates: Iterable[FilingCandidate],
    current: FilingCandidate,
    *,
    include_amendments: bool = False,
) -> FilingCandidate | None:
    """Immediately preceding filing of the same form type (earlier period of report).

    10-K -> previous 10-K; 10-Q -> previous 10-Q (for a Q1 that is the prior year's Q3).
    For the same period an original is preferred over an amendment (amendments are often
    partial, e.g. Part III only).
    """
    pool = _comparable_pool(candidates, current, include_amendments)
    if current.period_of_report is not None:
        current_period = current.period_of_report
        earlier = [
            c
            for c in pool
            if c.period_of_report is not None and c.period_of_report < current_period
        ]
        return max(
            earlier,
            key=lambda c: (c.period_of_report, not c.is_amendment, c.filing_date),
            default=None,
        )
    earlier = [c for c in pool if c.filing_date < current.filing_date]
    return max(earlier, key=lambda c: (c.filing_date, not c.is_amendment), default=None)


def one_year_earlier(day: date) -> date:
    """Same calendar day one year earlier (Feb 29 -> Feb 28)."""
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return day.replace(year=day.year - 1, day=28)


def select_prior_year(
    candidates: Iterable[FilingCandidate],
    current: FilingCandidate,
    *,
    window_days: int = PRIOR_YEAR_WINDOW_DAYS,
    include_amendments: bool = False,
) -> FilingCandidate | None:
    """Same-form filing whose period of report is ~1 year before the current one.

    Tolerates 52/53-week fiscal calendars (e.g. 2026-09-26 vs 2025-09-27) with a
    ``+/- window_days`` window; the closest match wins, originals before amendments.
    """
    if current.period_of_report is None:
        return None
    target = one_year_earlier(current.period_of_report)
    scored: list[tuple[int, bool, int, FilingCandidate]] = []
    for c in _comparable_pool(candidates, current, include_amendments):
        if c.period_of_report is None:
            continue
        distance = abs((c.period_of_report - target).days)
        if distance <= window_days:
            scored.append((distance, c.is_amendment, -c.filing_date.toordinal(), c))
    if not scored:
        return None
    return min(scored, key=lambda s: s[:3])[3]


def earnings_release_window(
    current: FilingCandidate, *, lookahead_days: int = EARNINGS_RELEASE_LOOKAHEAD_DAYS
) -> tuple[date, date]:
    """Filing-date window for the earnings 8-K: period end .. current filing + lookahead."""
    end = current.filing_date + timedelta(days=lookahead_days)
    start = current.period_of_report or (
        current.filing_date - timedelta(days=EARNINGS_RELEASE_FALLBACK_LOOKBACK_DAYS)
    )
    return min(start, end), end


def select_earnings_release(
    candidates: Iterable[FilingCandidate],
    current: FilingCandidate,
    *,
    lookahead_days: int = EARNINGS_RELEASE_LOOKAHEAD_DAYS,
    include_amendments: bool = False,
) -> FilingCandidate | None:
    """8-K with Item 2.02 filed near the current filing.

    Window: current period of report .. current filing date + ``lookahead_days``. The most
    recent one filed on/before the 10-Q/10-K wins; otherwise the earliest one after it.
    """
    start, end = earnings_release_window(current, lookahead_days=lookahead_days)
    allowed = _allowed_forms([EIGHT_K], include_amendments)
    pool = [
        c
        for c in candidates
        if c.form in allowed and "2.02" in c.items and start <= c.filing_date <= end
    ]
    on_or_before = [c for c in pool if c.filing_date <= current.filing_date]
    if on_or_before:
        return max(on_or_before, key=lambda c: (c.filing_date, c.accession_number))
    return min(pool, key=lambda c: (c.filing_date, c.accession_number), default=None)


# ---------------------------------------------------------------------------
# Fiscal-period labels ("Q3 2026", "FY 2025")
# ---------------------------------------------------------------------------


def normalize_fiscal_year_end_month(period_end: date) -> int:
    """Month a fiscal period ending on ``period_end`` belongs to (days 1-7 -> prior month).

    52/53-week years close on the weekday nearest a month end, which can drift into the
    first week of the next month (edgartools uses the same rule).
    """
    if period_end.day <= 7:
        return 12 if period_end.month == 1 else period_end.month - 1
    return period_end.month


def fiscal_year_for_label(period_end: date, fiscal_year_end_month: int) -> int:
    """Fiscal year named by the calendar year in which it ends (edgartools convention)."""
    if period_end.month == 1 and period_end.day <= 7:
        return period_end.year - 1
    if period_end.month == fiscal_year_end_month % 12 + 1 and period_end.day <= 7:
        return period_end.year
    if period_end.month > fiscal_year_end_month:
        return period_end.year + 1
    return period_end.year


def derive_fiscal_period_label(
    form: str, period_of_report: date | None, fiscal_year_end_month: int | None
) -> str | None:
    """Statement column label implied by the period end date and fiscal year-end month."""
    if period_of_report is None or fiscal_year_end_month is None:
        return None
    if not 1 <= fiscal_year_end_month <= 12:
        return None
    base = form.removesuffix("/A")
    fiscal_year = fiscal_year_for_label(period_of_report, fiscal_year_end_month)
    if base == "10-K":
        return f"FY {fiscal_year}"
    if base != "10-Q":
        return None
    months_after_fye = (
        normalize_fiscal_year_end_month(period_of_report) - fiscal_year_end_month
    ) % 12
    quarter = {3: 1, 6: 2, 9: 3}.get(months_after_fye)
    return f"Q{quarter} {fiscal_year}" if quarter else None


def label_from_dei(form: str, fiscal_period: Any, fiscal_year: Any) -> str | None:
    """``("Q3", "2026") -> "Q3 2026"`` from XBRL dei focus facts; ``None`` if inconsistent."""
    if fiscal_period is None or fiscal_year is None:
        return None
    period = str(fiscal_period).strip().upper()
    year = str(fiscal_year).strip()
    if not re.fullmatch(r"\d{4}", year):
        return None
    base = form.removesuffix("/A")
    if base == "10-K" and period == "FY":
        return f"FY {year}"
    if base == "10-Q" and period in {"Q1", "Q2", "Q3", "Q4"}:
        return f"{period} {year}"
    return None


def infer_fiscal_year_end_month(candidates: Iterable[FilingCandidate]) -> int | None:
    """Fiscal year-end month from the newest 10-K's period of report (``None`` if no 10-K)."""
    tenks = [c for c in candidates if c.base_form == "10-K" and c.period_of_report is not None]
    newest = max(tenks, key=lambda c: (c.period_of_report, not c.is_amendment), default=None)
    if newest is None or newest.period_of_report is None:
        return None
    return normalize_fiscal_year_end_month(newest.period_of_report)


def choose_fiscal_period_label(
    form: str,
    *,
    dei_label: str | None,
    date_label: str | None,
    available: Sequence[str],
) -> tuple[str | None, list[AnalysisWarning]]:
    """Pick the label that exists among the fetched statement columns.

    10-Q prefers the date-derived label (it mirrors how edgartools labels quarterly
    columns); 10-K prefers the XBRL dei label (edgartools trusts the SEC fiscal year for
    annual columns). Disagreements and unverifiable labels are reported as warnings.
    """
    warnings: list[AnalysisWarning] = []
    if dei_label and date_label and dei_label != date_label:
        warnings.append(
            _warning(
                "fiscal_period_label_conflict",
                f"XBRL dei fiscal focus says {dei_label!r} but the period end date implies "
                f"{date_label!r}; using whichever exists among the statement columns.",
            )
        )
    ordered = (
        [dei_label, date_label] if form.removesuffix("/A") == "10-K" else [date_label, dei_label]
    )
    options = list(dict.fromkeys(label for label in ordered if label))
    available_set = set(available)
    for label in options:
        if label in available_set:
            return label, warnings
    shown = ", ".join(repr(x) for x in options) or "none"
    if not available:
        message = (
            f"Could not verify the current filing's fiscal period (candidates: {shown}): no "
            "statement columns were fetched."
        )
    else:
        message = (
            f"Could not match the current filing to a statement column (candidates: {shown}; "
            f"columns: {list(available)}). Metrics fall back to the newest column "
            f"{available[0]!r}, which may be an EARLIER period if SEC company facts do not "
            "include this filing yet."
        )
    warnings.append(_warning("fiscal_period_label_unverified", message))
    return None, warnings


# ---------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------

_STATEMENT_SPECS: tuple[tuple[str, str, StatementKind, Literal["quarterly", "annual"]], ...] = (
    ("income_quarterly", "income_statement", "income", "quarterly"),
    ("balance_sheet_quarterly", "balance_sheet", "balance_sheet", "quarterly"),
    ("cash_flow_quarterly", "cash_flow_statement", "cash_flow", "quarterly"),
    ("income_annual", "income_statement", "income", "annual"),
    ("balance_sheet_annual", "balance_sheet", "balance_sheet", "annual"),
    ("cash_flow_annual", "cash_flow_statement", "cash_flow", "annual"),
)


def _warning(code: str, message: str) -> AnalysisWarning:
    logger.info("[fetcher:%s] %s", code, message)
    return AnalysisWarning(source="fetcher", code=code, message=message)


def _describe(exc: BaseException) -> str:
    """``"KeyError: 'x'"``, or just the class name when the exception has no message."""
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def statement_table_from_frame(
    df: pd.DataFrame, *, statement: StatementKind, frequency: Literal["quarterly", "annual"]
) -> tuple[StatementTable | None, list[AnalysisWarning]]:
    """Sanitize an edgartools statement frame and convert it (NaN -> ``None``).

    Blank labels fall back to the concept name; duplicate period columns keep the first.
    Returns ``None`` (plus a warning) when the frame has no period columns.
    """
    name = f"{statement} {frequency}"
    warnings: list[AnalysisWarning] = []
    frame = df.copy()
    if frame.columns.duplicated().any():
        dupes = sorted({str(c) for c in frame.columns[frame.columns.duplicated()]})
        warnings.append(
            _warning(
                "statement_duplicate_columns",
                f"{name}: duplicate columns {dupes} in the edgartools frame; kept the first.",
            )
        )
        frame = frame.loc[:, ~frame.columns.duplicated()]
    frame.index = [str(idx) for idx in frame.index]
    labels = frame["label"] if "label" in frame.columns else pd.Series(index=frame.index)
    frame["label"] = [
        lbl.strip() if isinstance(lbl, str) and lbl.strip() else concept
        for concept, lbl in zip(frame.index, labels, strict=True)
    ]
    if not any(is_period_label(c) for c in frame.columns):
        warnings.append(
            _warning("statement_empty", f"{name}: edgartools returned no period columns.")
        )
        return None, warnings
    table = StatementTable.from_dataframe(frame, statement=statement, frequency=frequency)
    return table, warnings


def fetch_financial_statements(
    company: Any, *, quarters: int = 8, years: int = 3
) -> tuple[FinancialStatements, list[AnalysisWarning]]:
    """Quarterly + annual income, balance sheet and cash flow from edgartools company facts.

    Each statement that cannot be fetched becomes ``None`` plus a warning.
    """
    tables: dict[str, StatementTable | None] = {}
    warnings: list[AnalysisWarning] = []
    for attr, method, kind, frequency in _STATEMENT_SPECS:
        periods = quarters if frequency == "quarterly" else years
        name = f"{kind} {frequency}"
        try:
            df = getattr(company, method)(periods=periods, period=frequency, as_dataframe=True)
        except Exception as exc:
            warnings.append(
                _warning(
                    "statement_fetch_failed",
                    f"{name}: edgartools {method}() failed: {_describe(exc)}",
                )
            )
            tables[attr] = None
            continue
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            warnings.append(
                _warning(
                    "statement_unavailable",
                    f"{name}: SEC company facts returned no data for this statement.",
                )
            )
            tables[attr] = None
            continue
        try:
            table, table_warnings = statement_table_from_frame(
                df, statement=kind, frequency=frequency
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            warnings.append(
                _warning(
                    "statement_parse_failed",
                    f"{name}: could not convert the edgartools frame: {exc}",
                )
            )
            tables[attr] = None
            continue
        warnings.extend(table_warnings)
        tables[attr] = table
    statements = FinancialStatements(**tables)
    for kind in ("income", "cash_flow"):
        quarterly = getattr(statements, f"{kind}_quarterly")
        annual = getattr(statements, f"{kind}_annual")
        if quarterly is not None and annual is not None:
            warnings.extend(check_quarterly_sums(quarterly, annual))
    return statements, warnings


def find_quarterly_annual_mismatches(
    quarterly: StatementTable, annual: StatementTable, *, rel_tol: float = 0.02
) -> list[tuple[str, str, float, float]]:
    """Flow rows whose four discrete quarters do not add up to the fiscal-year value.

    Only fiscal years with all of ``Q1..Q4`` present are checked; per-share and share-count
    rows are skipped (they do not add up), as are balance-type rows whose Q4 value equals the
    fiscal-year value (e.g. end-of-period cash inside a cash-flow frame). A mismatch usually
    means a year-to-date value leaked into a quarterly column.
    Returns ``(concept, "FY yyyy", quarter_sum, fy_value)``.
    """
    annual_values: dict[str, list[float]] = {}
    mismatches: list[tuple[str, str, float, float]] = []
    seen: set[tuple[str, str]] = set()
    for fy_label in annual.periods:
        year = fy_label.removeprefix("FY ")
        quarter_labels = [f"Q{q} {year}" for q in range(1, 5)]
        if not fy_label.startswith("FY ") or not all(
            q in quarterly.periods for q in quarter_labels
        ):
            continue
        annual_values = {}
        for annual_row in annual.rows:
            fy_value = annual_row.values.get(fy_label)
            if fy_value is not None:
                annual_values.setdefault(annual_row.concept, []).append(fy_value)
        for row in quarterly.rows:
            fy_candidates = annual_values.get(row.concept)
            if not fy_candidates or _PER_SHARE_OR_COUNT_RE.search(row.concept):
                continue
            values = [row.values.get(q) for q in quarter_labels]
            present = [v for v in values if v is not None]
            if len(present) != len(quarter_labels):
                continue
            total = float(sum(present))
            scale = max(abs(v) for v in [total, *present])
            tolerance = [max(rel_tol * max(scale, abs(fy)), 1.0) for fy in fy_candidates]
            if any(
                abs(total - fy) <= tol for fy, tol in zip(fy_candidates, tolerance, strict=True)
            ):
                continue
            # Balance-type (instant) row, e.g. end-of-period cash in a cash-flow frame: the Q4
            # value is the very same fact as the fiscal-year value, so require an exact match.
            if any(abs(present[-1] - fy) <= max(1e-9 * abs(fy), 0.5) for fy in fy_candidates):
                continue
            key = (row.concept, fy_label)
            if key not in seen:
                seen.add(key)
                mismatches.append((row.concept, fy_label, total, float(fy_candidates[0])))
    return mismatches


def check_quarterly_sums(
    quarterly: StatementTable, annual: StatementTable, *, max_listed: int = 5
) -> list[AnalysisWarning]:
    """Warning (if any) for quarterly flow values that do not sum to the annual value."""
    mismatches = find_quarterly_annual_mismatches(quarterly, annual)
    if not mismatches:
        return []
    listed = "; ".join(
        f"{concept} {fy} (Q1-Q4 sum {total:,.0f} vs {fy_value:,.0f})"
        for concept, fy, total, fy_value in mismatches[:max_listed]
    )
    more = f"; +{len(mismatches) - max_listed} more" if len(mismatches) > max_listed else ""
    return [
        _warning(
            "quarterly_annual_mismatch",
            f"{quarterly.statement}: quarterly values of {len(mismatches)} row(s) do not add up "
            "to the fiscal-year total, so those quarterly figures may be year-to-date or "
            f"inconsistently tagged in SEC company facts: {listed}{more}.",
        )
    ]


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class _CacheModel(BaseModel):
    model_config = ConfigDict(extra="forbid", ser_json_inf_nan="null")


class CachedAnalysis(_CacheModel):
    """Run-level data stored in the current filing's cache file."""

    include_amendments: bool
    quarters: int
    years: int
    statements: FinancialStatements
    fiscal_period_label: str | None = None
    prior_sequential_accession: str | None = None
    prior_year_accession: str | None = None
    earnings_release_accession: str | None = None
    warnings: list[AnalysisWarning] = Field(default_factory=list)
    fetched_at: datetime


class CacheEntry(_CacheModel):
    """One ``{accession_number}.json`` cache file."""

    format: Literal["earnings-analyzer/fetcher-cache"] = CACHE_FORMAT
    cache_version: int = CACHE_VERSION
    models_schema_version: str = SCHEMA_VERSION
    accession_number: str
    kind: Literal["filing_sections", "earnings_release"]
    cached_at: datetime
    sections_complete: bool = True
    filing_sections: FilingSections | None = None
    earnings_release: EarningsRelease | None = None
    warnings: list[AnalysisWarning] = Field(default_factory=list)
    analysis: CachedAnalysis | None = None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)  # mkstemp creates 0600; cache files are ordinary data
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


class FilingCache:
    """``{directory}/{accession_number}.json`` store with validation and atomic writes."""

    def __init__(self, directory: Path, *, read_enabled: bool = True) -> None:
        self.directory = directory
        self.read_enabled = read_enabled

    def path_for(self, accession_number: str) -> Path:
        return self.directory / f"{accession_number}.json"

    def load(
        self,
        accession_number: str,
        kind: Literal["filing_sections", "earnings_release"],
        warnings: list[AnalysisWarning],
    ) -> CacheEntry | None:
        """Valid entry or ``None``; corrupt/mismatched files add a warning (then refetch)."""
        if not self.read_enabled:
            return None
        path = self.path_for(accession_number)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            warnings.append(
                _warning("cache_corrupt", f"Ignoring unreadable cache file {path}: {exc}")
            )
            return None
        if not isinstance(raw, dict) or raw.get("format") != CACHE_FORMAT:
            warnings.append(
                _warning("cache_corrupt", f"Ignoring cache file {path}: not a fetcher cache file.")
            )
            return None
        version = (raw.get("cache_version"), raw.get("models_schema_version"))
        if version != (CACHE_VERSION, SCHEMA_VERSION):
            warnings.append(
                _warning(
                    "cache_version_mismatch",
                    f"Ignoring cache file {path}: written by cache v{version[0]} / schema "
                    f"{version[1]}, expected v{CACHE_VERSION} / schema {SCHEMA_VERSION}.",
                )
            )
            return None
        try:
            entry = CacheEntry.model_validate(raw)
        except ValidationError as exc:
            warnings.append(
                _warning(
                    "cache_corrupt",
                    f"Ignoring invalid cache file {path}: {exc.error_count()} validation error(s).",
                )
            )
            return None
        payload_ok = (
            entry.filing_sections is not None
            if kind == "filing_sections"
            else entry.earnings_release is not None
        )
        if entry.accession_number != accession_number or entry.kind != kind or not payload_ok:
            warnings.append(
                _warning(
                    "cache_corrupt",
                    f"Ignoring cache file {path}: it does not hold the {kind} of "
                    f"{accession_number}.",
                )
            )
            return None
        return entry

    def save(self, entry: CacheEntry, warnings: list[AnalysisWarning]) -> None:
        path = self.path_for(entry.accession_number)
        try:
            _atomic_write_text(path, entry.model_dump_json(indent=2))
        except OSError as exc:
            warnings.append(
                _warning("cache_write_failed", f"Could not write cache file {path}: {exc}")
            )


# ---------------------------------------------------------------------------
# Filing payloads (sections, earnings release)
# ---------------------------------------------------------------------------


def build_filing_ref(
    candidate: FilingCandidate,
    *,
    ticker: str,
    cik: int,
    company_name: str,
    fiscal_period_label: str | None = None,
) -> FilingRef:
    """``FilingRef`` with the deterministic index URL and the primary-document URL."""
    filer_cik = candidate.cik or cik
    primary_url = None
    if candidate.primary_document and _SAFE_DOCUMENT_RE.match(candidate.primary_document):
        primary_url = (
            f"{SEC_URL_PREFIX}Archives/edgar/data/{int(filer_cik)}/"
            f"{candidate.accession_number.replace('-', '')}/{candidate.primary_document}"
        )
    return FilingRef(
        ticker=ticker,
        cik=filer_cik,
        company_name=candidate.company_name or company_name,
        form=candidate.form,
        filing_date=candidate.filing_date,
        period_of_report=candidate.period_of_report,
        accession_number=candidate.accession_number,
        sec_url=FilingRef.build_index_url(filer_cik, candidate.accession_number),
        primary_document_url=primary_url,
        fiscal_period_label=fiscal_period_label,
    )


def extract_filing_sections(
    filing: Any, ref: FilingRef
) -> tuple[FilingSections, list[AnalysisWarning], bool]:
    """Run ``diff_engine.extract_sections`` on ``filing.obj()``.

    Returns ``(sections, warnings, complete)``; ``complete`` is False when parsing or
    extraction raised (the result is then not cached, so a later run retries).
    """
    label = f"{ref.form} {ref.accession_number}"
    try:
        report = filing.obj()
    except Exception as exc:
        return (
            FilingSections(filing=ref),
            [
                _warning(
                    "filing_parse_failed",
                    f"{label}: edgartools could not parse the filing: {_describe(exc)}",
                )
            ],
            False,
        )
    if report is None:
        return (
            FilingSections(filing=ref),
            [_warning("filing_parse_failed", f"{label}: edgartools returned no report object.")],
            False,
        )
    try:
        raw_sections = diff_engine.extract_sections(report, ref.form)
    except Exception as exc:
        return (
            FilingSections(filing=ref),
            [
                _warning(
                    "section_extraction_failed",
                    f"{label}: narrative section extraction failed: {_describe(exc)}",
                )
            ],
            False,
        )
    sections = {
        str(name): text
        for name, text in (raw_sections or {}).items()
        if isinstance(text, str) and text.strip()
    }
    warnings: list[AnalysisWarning] = []
    if not sections:
        warnings.append(
            _warning(
                "no_sections_extracted",
                f"{label}: no Risk Factors / MD&A text could be located in the filing.",
            )
        )
    return FilingSections(filing=ref, sections=sections), warnings, True


def choose_press_release_attachment(attachments: Iterable[Any]) -> Any | None:
    """EX-99.1, else EX-99.01, else EX-99, else an EX-99.x described as a release."""
    items = list(attachments)

    def doc_type(att: Any) -> str:
        return str(getattr(att, "document_type", "") or "").strip().upper()

    for wanted in PRESS_RELEASE_EXHIBIT_TYPES:
        for att in items:
            if doc_type(att) == wanted:
                return att
    for att in items:
        description = str(getattr(att, "description", "") or "").upper()
        if doc_type(att).startswith("EX-99") and "RELEASE" in description:
            return att
    return None


def cap_text(text: str, max_chars: int) -> tuple[str, bool]:
    """``text[:max_chars]`` and whether it was truncated."""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def build_earnings_release(
    filing: Any,
    ref: FilingRef,
    items: Sequence[str],
    *,
    max_chars: int = EARNINGS_RELEASE_MAX_CHARS,
) -> tuple[EarningsRelease | None, list[AnalysisWarning]]:
    """Press-release exhibit text (EX-99.1 ...) or, failing that, the 8-K body text."""
    warnings: list[AnalysisWarning] = []
    label = f"8-K {ref.accession_number}"
    text: str | None = None
    exhibit: str | None = None
    try:
        attachment = choose_press_release_attachment(filing.attachments)
    except Exception as exc:
        attachment = None
        warnings.append(
            _warning(
                "earnings_release_attachments_failed",
                f"{label}: could not list attachments: {_describe(exc)}",
            )
        )
    if attachment is not None:
        exhibit = str(getattr(attachment, "document_type", "") or "").strip().upper() or None
        try:
            content = attachment.text()
            text = content.strip() if isinstance(content, str) else None
        except Exception as exc:
            warnings.append(
                _warning(
                    "earnings_release_exhibit_failed",
                    f"{label}: could not read {exhibit}: {_describe(exc)}",
                )
            )
    if not text:
        exhibit = None
        warnings.append(
            _warning(
                "earnings_release_exhibit_missing",
                f"{label}: no readable press-release exhibit (EX-99.1/EX-99); "
                "using the 8-K body text instead.",
            )
        )
        try:
            content = filing.text()
            text = content.strip() if isinstance(content, str) else None
        except Exception as exc:
            warnings.append(
                _warning(
                    "earnings_release_text_failed",
                    f"{label}: could not read the 8-K body: {_describe(exc)}",
                )
            )
    if not text:
        warnings.append(
            _warning(
                "earnings_release_text_unavailable",
                f"{label}: no earnings-release text could be extracted.",
            )
        )
        return None, warnings
    text, truncated = cap_text(text, max_chars)
    if truncated:
        warnings.append(
            _warning(
                "earnings_release_truncated",
                f"{label}: earnings-release text truncated to {max_chars:,} characters.",
            )
        )
    release = EarningsRelease(
        filing=ref, items=list(items), exhibit=exhibit, text=text, truncated=truncated
    )
    return release, warnings


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------


def _ticker_dir(transcripts_dir: Path, ticker: str) -> Path | None:
    exact = transcripts_dir / ticker
    if exact.is_dir():
        return exact
    if not transcripts_dir.is_dir():
        return None
    for child in sorted(transcripts_dir.iterdir()):
        if child.is_dir() and child.name.upper() == ticker:
            return child
    return None


def find_latest_transcript(transcripts_dir: Path, ticker: str) -> Path | None:
    """Newest non-empty ``.txt``/``.md`` in ``{transcripts_dir}/{TICKER}/`` by mtime."""
    directory = _ticker_dir(transcripts_dir, ticker.strip().upper())
    if directory is None:
        return None
    best: tuple[int, str, Path] | None = None
    for path in directory.iterdir():
        if path.name.startswith(".") or path.suffix.lower() not in TRANSCRIPT_SUFFIXES:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if not path.is_file() or stat.st_size == 0:
            continue
        key = (stat.st_mtime_ns, path.name, path)
        if best is None or key[:2] > best[:2]:
            best = key
    return best[2] if best else None


def load_transcript(
    ticker: str,
    *,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    explicit_path: Path | None = None,
    max_chars: int = TRANSCRIPT_MAX_CHARS,
) -> Transcript | None:
    """Explicit path wins (error if missing); else newest ``.txt``/``.md`` in
    ``{transcripts_dir}/{TICKER}/`` by modification time; ``None`` if there is none.

    Text is read as UTF-8 (undecodable bytes replaced) and capped at ``max_chars``
    (``truncated=True``). Transcripts are local files and are never cached.
    """
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise FetchError(f"Transcript file not found: {path}")
        source: Literal["explicit", "auto_discovered"] = "explicit"
    else:
        found = find_latest_transcript(Path(transcripts_dir), ticker)
        if found is None:
            return None
        path = found
        source = "auto_discovered"
    try:
        text = path.read_bytes().decode("utf-8", errors="replace").lstrip("﻿")
    except OSError as exc:
        raise FetchError(f"Could not read transcript file {path}: {exc}") from exc
    if not text.strip():
        if source == "explicit":
            raise FetchError(f"Transcript file is empty: {path}")
        return None
    text, truncated = cap_text(text, max_chars)
    if truncated:
        logger.info("Transcript %s truncated to %d characters", path, max_chars)
    return Transcript(path=str(path), text=text, source=source, truncated=truncated)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _edgar_company(ticker: str) -> Any:
    from edgar import Company

    return Company(ticker)


def normalize_ticker(ticker: str) -> str:
    """Upper-cased, validated ticker (also used as a cache directory name)."""
    symbol = (ticker or "").strip().upper()
    if not _TICKER_RE.match(symbol):
        raise FetchError(
            f"Invalid ticker {ticker!r}: expected letters/digits (optionally '.' or '-'), "
            "e.g. AMD or BRK-B."
        )
    return symbol


def _lookup_company(factory: CompanyFactory, ticker: str) -> Any:
    try:
        company = factory(ticker)
    except Exception as exc:
        if type(exc).__name__ == "CompanyNotFoundError":
            raise FetchError(
                f"Unknown ticker {ticker!r}: SEC EDGAR has no company registered under it. "
                "Check the symbol (e.g. AMD, MSFT, BRK-B)."
            ) from exc
        raise FetchError(f"Could not look up {ticker!r} on SEC EDGAR: {_describe(exc)}") from exc
    try:
        found = bool(company)
    except Exception:
        found = True
    if company is None or not found:
        raise FetchError(f"Unknown ticker {ticker!r}: SEC EDGAR returned no company data.")
    return company


def _list_candidates(
    company: Any, *, include_amendments: bool, full: bool
) -> list[FilingCandidate]:
    """10-Q/10-K (+ amendments when requested) and 8-K candidates from the submissions data."""
    periodic = company.get_filings(
        form=list(PERIODIC_FORMS), amendments=include_amendments, trigger_full_load=full
    )
    current_reports = company.get_filings(
        form=EIGHT_K, amendments=include_amendments, trigger_full_load=full
    )
    return candidates_from_filings(periodic) + candidates_from_filings(current_reports)


@dataclass
class _Run:
    """Mutable state of one ``fetch_analysis_inputs`` call."""

    ticker: str
    cik: int
    company_name: str
    company: Any
    candidates: list[FilingCandidate]
    cache: FilingCache
    include_amendments: bool
    warnings: list[AnalysisWarning] = field(default_factory=list)
    full_history_loaded: bool = False
    all_from_cache: bool = True

    def ref(self, candidate: FilingCandidate, label: str | None = None) -> FilingRef:
        return build_filing_ref(
            candidate,
            ticker=self.ticker,
            cik=self.cik,
            company_name=self.company_name,
            fiscal_period_label=label,
        )

    def load_full_history(self) -> None:
        if self.full_history_loaded:
            return
        self.full_history_loaded = True
        try:
            more = _list_candidates(
                self.company, include_amendments=self.include_amendments, full=True
            )
        except Exception as exc:
            self.warnings.append(
                _warning(
                    "filing_history_unavailable",
                    f"Could not load the full filing history: {_describe(exc)}",
                )
            )
            return
        known = {c.accession_number for c in self.candidates}
        self.candidates.extend(c for c in more if c.accession_number not in known)

    def find(self, accession_number: str) -> FilingCandidate | None:
        found = next((c for c in self.candidates if c.accession_number == accession_number), None)
        if found is not None:
            return found
        try:
            filings = self.company.get_filings(accession_number=accession_number)
        except Exception as exc:
            logger.info("Accession lookup %s failed: %s", accession_number, exc)
            return None
        for candidate in candidates_from_filings(filings):
            if candidate.accession_number == accession_number:
                self.candidates.append(candidate)
                return candidate
        return None


def _select_comparables(
    run: _Run, current: FilingCandidate
) -> tuple[FilingCandidate | None, FilingCandidate | None, list[AnalysisWarning]]:
    is_quarterly = current.base_form == "10-Q"

    def select() -> tuple[FilingCandidate | None, FilingCandidate | None]:
        prior_seq = select_prior_sequential(
            run.candidates, current, include_amendments=run.include_amendments
        )
        prior_yr = (
            select_prior_year(run.candidates, current, include_amendments=run.include_amendments)
            if is_quarterly
            else None
        )
        return prior_seq, prior_yr

    prior_seq, prior_yr = select()
    if prior_seq is None or (is_quarterly and prior_yr is None):
        run.load_full_history()
        prior_seq, prior_yr = select()

    warnings: list[AnalysisWarning] = []
    when = f"before period {current.period_of_report}" if current.period_of_report else "earlier"
    if prior_seq is None:
        warnings.append(
            _warning(
                "prior_sequential_not_found",
                f"No earlier {current.base_form} on file for {run.ticker} {when}; the "
                "sequential narrative diff will be empty.",
            )
        )
    elif current.period_of_report and prior_seq.period_of_report:
        gap = (current.period_of_report - prior_seq.period_of_report).days
        limit = MAX_SEQUENTIAL_GAP_DAYS.get(current.base_form, 400)
        if gap > limit:
            warnings.append(
                _warning(
                    "prior_sequential_gap",
                    f"The preceding {current.base_form} ({prior_seq.accession_number}, period "
                    f"{prior_seq.period_of_report}) is {gap} days before the current period; "
                    "filings may be missing in between.",
                )
            )
    if is_quarterly and prior_yr is None:
        target = one_year_earlier(current.period_of_report) if current.period_of_report else None
        warnings.append(
            _warning(
                "prior_year_not_found",
                f"No {current.base_form} for the same quarter one year earlier"
                + (f" (period near {target})" if target else "")
                + f" found for {run.ticker}; the year-over-year narrative diff is skipped.",
            )
        )
    return prior_seq, prior_yr, warnings


def _current_label(
    run: _Run, current: FilingCandidate, statements: FinancialStatements
) -> tuple[str | None, list[AnalysisWarning]]:
    """Fiscal label of the current filing, verified against the statement columns."""
    dei_label: str | None = None
    fye_month: int | None = None
    if current.handle is not None:
        try:
            xbrl = current.handle.xbrl()
            info = getattr(xbrl, "entity_info", None) or {}
            dei_label = label_from_dei(
                current.form, info.get("fiscal_period"), info.get("fiscal_year")
            )
            month, day = info.get("fiscal_year_end_month"), info.get("fiscal_year_end_day")
            if isinstance(month, int) and 1 <= month <= 12:
                fye_month = month
                if isinstance(day, int) and day <= 7:
                    fye_month = 12 if month == 1 else month - 1
        except Exception as exc:
            logger.info("XBRL dei lookup for %s failed: %s", current.accession_number, exc)
    if fye_month is None:
        fye_month = infer_fiscal_year_end_month(run.candidates)
    date_label = derive_fiscal_period_label(current.form, current.period_of_report, fye_month)
    return choose_fiscal_period_label(
        current.form,
        dei_label=dei_label,
        date_label=date_label,
        available=_statement_periods(statements, current.base_form),
    )


def _statement_periods(statements: FinancialStatements, base_form: str) -> list[str]:
    if base_form == "10-K":
        tables = [statements.income_annual, statements.cash_flow_annual]
    else:
        tables = [
            statements.income_quarterly,
            statements.cash_flow_quarterly,
            statements.balance_sheet_quarterly,
        ]
    periods: dict[str, None] = {}
    for table in tables:
        if table is not None:
            for period in table.periods:
                periods.setdefault(period, None)
    return list(periods)


def _prior_label(
    run: _Run, candidate: FilingCandidate, statements: FinancialStatements
) -> str | None:
    label = derive_fiscal_period_label(
        candidate.form, candidate.period_of_report, infer_fiscal_year_end_month(run.candidates)
    )
    return label if label in _statement_periods(statements, candidate.base_form) else None


def _with_label(sections: FilingSections, label: str | None) -> FilingSections:
    if sections.filing.fiscal_period_label == label:
        return sections
    return sections.model_copy(
        update={"filing": sections.filing.model_copy(update={"fiscal_period_label": label})}
    )


def _filing_sections(
    run: _Run,
    candidate: FilingCandidate,
    *,
    label: str | None,
    entry: CacheEntry | None = None,
    analysis: CachedAnalysis | None = None,
) -> FilingSections:
    """Sections for one 10-Q/10-K: from cache when complete, else extracted and cached.

    ``analysis`` (current filing only) is (re)written into the accession's cache file.
    """
    if entry is None:
        entry = run.cache.load(candidate.accession_number, "filing_sections", run.warnings)
    if entry is not None and entry.sections_complete and entry.filing_sections is not None:
        sections = _with_label(entry.filing_sections, label)
        run.warnings.extend(entry.warnings)
        needs_write = analysis is not None and entry.analysis != analysis
        if needs_write:
            run.cache.save(
                entry.model_copy(update={"analysis": analysis, "filing_sections": sections}),
                run.warnings,
            )
        return sections

    run.all_from_cache = False
    ref = run.ref(candidate, label)
    if candidate.handle is None:
        sections, warnings, complete = (
            FilingSections(filing=ref),
            [
                _warning(
                    "filing_unavailable",
                    f"{candidate.form} {candidate.accession_number}: filing object unavailable.",
                )
            ],
            False,
        )
    else:
        sections, warnings, complete = extract_filing_sections(candidate.handle, ref)
    run.warnings.extend(warnings)
    if complete or analysis is not None:
        run.cache.save(
            CacheEntry(
                accession_number=candidate.accession_number,
                kind="filing_sections",
                cached_at=datetime.now(UTC),
                sections_complete=complete,
                filing_sections=sections,
                warnings=warnings if complete else [],
                analysis=analysis,
            ),
            run.warnings,
        )
    return sections


def _earnings_release(run: _Run, accession_number: str) -> EarningsRelease | None:
    entry = run.cache.load(accession_number, "earnings_release", run.warnings)
    if entry is not None and entry.earnings_release is not None:
        run.warnings.extend(entry.warnings)
        return entry.earnings_release
    run.all_from_cache = False
    candidate = run.find(accession_number)
    if candidate is None or candidate.handle is None:
        run.warnings.append(
            _warning(
                "earnings_release_unavailable",
                f"8-K {accession_number}: filing could not be retrieved from SEC EDGAR.",
            )
        )
        return None
    release, warnings = build_earnings_release(
        candidate.handle, run.ref(candidate), candidate.items
    )
    run.warnings.extend(warnings)
    if release is not None:
        run.cache.save(
            CacheEntry(
                accession_number=accession_number,
                kind="earnings_release",
                cached_at=datetime.now(UTC),
                earnings_release=release,
                warnings=warnings,
            ),
            run.warnings,
        )
    return release


def _dedupe(warnings: Iterable[AnalysisWarning]) -> list[AnalysisWarning]:
    seen: set[tuple[str, str, str]] = set()
    out: list[AnalysisWarning] = []
    for warning in warnings:
        key = (warning.source, warning.code, warning.message)
        if key not in seen:
            seen.add(key)
            out.append(warning)
    return out


def fetch_analysis_inputs(
    ticker: str,
    *,
    form: FormChoice = "auto",
    include_amendments: bool = False,
    refresh: bool = False,
    transcript_path: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    quarters: int = 8,
    years: int = 3,
    company_factory: CompanyFactory | None = None,
) -> FetchResult:
    """Fetch (or load from cache) the latest 10-Q/10-K and everything compared against it.

    * ``form="auto"``: newest of 10-Q/10-K. Amendments excluded unless ``include_amendments``.
    * Prior comparables: 10-K -> previous 10-K (``prior_sequential``); 10-Q -> immediately
      preceding 10-Q (``prior_sequential``) and same fiscal quarter a year earlier (``prior_year``).
    * Statements: ``quarters`` discrete quarters + ``years`` fiscal years of income, balance
      sheet and cash flow (edgartools company facts), stored as ``StatementTable``.
    * Latest 8-K with Item 2.02 filed near the current period, with EX-99.1 text if present.
    * Transcript via ``load_transcript``.
    * Cache: ``{cache_dir}/{TICKER}/{accession_number}.json``; ``refresh=True`` bypasses it.

    Non-fatal gaps become ``AnalysisWarning`` entries in ``FetchResult.warnings``.
    ``company_factory`` (ticker -> edgartools-like ``Company``) is a test seam; when omitted
    the SEC identity is configured first (``EdgarIdentityError`` if missing).
    """
    symbol = normalize_ticker(ticker)
    _form_bases(form)  # validates
    if quarters < 1 or years < 1:
        raise ValueError("quarters and years must be >= 1")
    # Local and never cached: load first so a bad --transcript path fails before any SEC I/O.
    transcript = load_transcript(
        symbol, transcripts_dir=transcripts_dir, explicit_path=transcript_path
    )
    factory = company_factory
    if factory is None:
        configure_identity()
        factory = _edgar_company
    company = _lookup_company(factory, symbol)
    cik = int(company.cik)
    company_name = str(getattr(company, "name", None) or symbol)

    try:
        candidates = _list_candidates(company, include_amendments=include_amendments, full=False)
    except Exception as exc:
        raise FetchError(f"Could not list SEC filings for {symbol}: {_describe(exc)}") from exc
    run = _Run(
        ticker=symbol,
        cik=cik,
        company_name=company_name,
        company=company,
        candidates=candidates,
        cache=FilingCache(Path(cache_dir) / symbol, read_enabled=not refresh),
        include_amendments=include_amendments,
    )
    current = select_current_filing(run.candidates, form, include_amendments=include_amendments)
    if current is None:
        run.load_full_history()
        current = select_current_filing(run.candidates, form, include_amendments=include_amendments)
    if current is None:
        wanted = "10-Q or 10-K" if form == "auto" else form
        raise FetchError(f"No {wanted} filing on SEC EDGAR for {symbol} ({company_name}).")
    logger.info("Current filing for %s: %s %s", symbol, current.form, current.accession_number)

    current_entry = run.cache.load(current.accession_number, "filing_sections", run.warnings)
    analysis = current_entry.analysis if current_entry is not None else None
    if analysis is not None and (
        analysis.include_amendments != include_amendments
        or analysis.quarters != quarters
        or analysis.years != years
    ):
        analysis = None

    analysis_is_fresh = analysis is None
    if analysis is None:
        run.all_from_cache = False
        run_warnings: list[AnalysisWarning] = []
        if current.is_amendment:
            run_warnings.append(
                _warning(
                    "current_filing_is_amendment",
                    f"The analyzed filing is an amendment ({current.form}); it may restate "
                    "or only partially repeat the original.",
                )
            )
        statements, statement_warnings = fetch_financial_statements(
            company, quarters=quarters, years=years
        )
        run_warnings.extend(statement_warnings)
        prior_seq, prior_yr, comparable_warnings = _select_comparables(run, current)
        run_warnings.extend(comparable_warnings)
        release_candidate = select_earnings_release(
            run.candidates, current, include_amendments=include_amendments
        )
        if release_candidate is None:
            start, end = earnings_release_window(current)
            run_warnings.append(
                _warning(
                    "earnings_release_not_found",
                    f"No 8-K with Item 2.02 (results of operations) filed between {start} and "
                    f"{end} for {symbol}; no earnings-release text is available.",
                )
            )
        label, label_warnings = _current_label(run, current, statements)
        run_warnings.extend(label_warnings)
        analysis = CachedAnalysis(
            include_amendments=include_amendments,
            quarters=quarters,
            years=years,
            statements=statements,
            fiscal_period_label=label,
            prior_sequential_accession=prior_seq.accession_number if prior_seq else None,
            prior_year_accession=prior_yr.accession_number if prior_yr else None,
            earnings_release_accession=(
                release_candidate.accession_number if release_candidate else None
            ),
            warnings=run_warnings,
            fetched_at=datetime.now(UTC),
        )
    run.warnings.extend(analysis.warnings)

    current_sections = _filing_sections(
        run,
        current,
        label=analysis.fiscal_period_label,
        entry=current_entry,
        analysis=analysis,
    )

    def comparable(accession_number: str | None, role: str) -> FilingSections | None:
        if accession_number is None:
            return None
        candidate = run.find(accession_number)
        if candidate is None:
            run.all_from_cache = False
            run.warnings.append(
                _warning(
                    f"{role}_unavailable",
                    f"Comparable filing {accession_number} is no longer listed on SEC EDGAR.",
                )
            )
            return None
        return _filing_sections(
            run, candidate, label=_prior_label(run, candidate, analysis.statements)
        )

    prior_sequential = comparable(analysis.prior_sequential_accession, "prior_sequential")
    prior_year = comparable(analysis.prior_year_accession, "prior_year")
    release = (
        _earnings_release(run, analysis.earnings_release_accession)
        if analysis.earnings_release_accession
        else None
    )

    if transcript is None:
        run.warnings.append(
            _warning(
                "transcript_not_found",
                f"No earnings-call transcript in {Path(transcripts_dir) / symbol}/ "
                "(.txt/.md); management commentary comes from the 8-K release only.",
            )
        )
    elif transcript.truncated:
        run.warnings.append(
            _warning(
                "transcript_truncated",
                f"Transcript {transcript.path} truncated to {TRANSCRIPT_MAX_CHARS:,} characters.",
            )
        )

    from_cache = run.all_from_cache
    return FetchResult(
        ticker=symbol,
        cik=cik,
        company_name=company_name,
        form=current.form,
        current=current_sections,
        prior_sequential=prior_sequential,
        prior_year=prior_year,
        statements=analysis.statements,
        earnings_release=release,
        transcript=transcript,
        warnings=_dedupe(run.warnings),
        # The analysis timestamp is when SEC data was fetched (this run, or the cached run);
        # a partial cache hit mixes both, so it is stamped now.
        fetched_at=(analysis.fetched_at if analysis_is_fresh or from_cache else datetime.now(UTC)),
        from_cache=from_cache,
    )
