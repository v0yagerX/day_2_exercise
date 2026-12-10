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
* Cache layout: ``{cache_dir}/{fs_safe_component(TICKER)}/{accession_number}.json``, one
  file per accession. 10-Q/10-K files hold ``FilingSections``; the *current* filing's file
  also holds the statements snapshot, the fiscal-period label and the selected comparable
  accessions, so a re-run needs nothing from SEC except the filing-list lookup. 8-K files
  hold the ``EarningsRelease`` (never one built after a failed exhibit download). Corrupt or
  version-mismatched files are ignored and refetched; writes are atomic (temp file +
  ``os.replace``). Cache trouble is summarized in one info-severity ``cache_problems`` note.
* Nothing here prints. Non-fatal problems become ``AnalysisWarning`` entries (also logged at
  INFO level) with plain-English messages: ``severity="info"`` for benign notes, the default
  ``"warning"`` for data-quality gaps. Only user-actionable fatal problems raise:
  ``InputError`` (bad user input: malformed ticker, unusable transcript file; CLI exit 2),
  ``FetchError`` (SEC-side problems, e.g. no 10-Q/10-K on file) and ``EdgarIdentityError``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from earnings_analyzer import diff_engine
from earnings_analyzer.metrics import CONCEPT_CANDIDATES
from earnings_analyzer.models import (
    CANONICAL_SECTIONS,
    PERIOD_LABEL_RE,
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
    StatementRow,
    StatementTable,
    Transcript,
    WarningSeverity,
    coerce_finite,
    fs_safe_component,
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
#: Window length after the period end for an amendment whose original filing is not on file.
AMENDMENT_RELEASE_WINDOW_DAYS = 100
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
    r"PerShare|Per(?:Basic|Diluted)Share|SharesOutstanding|NumberOf\w*Share|SharesIssued"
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


#: Contact emails of the documentation placeholders (``.env.example``, README, the error
#: message below): an identity using one of them was copied without being edited.
PLACEHOLDER_IDENTITY_EMAILS = frozenset({"jane.analyst@example.com", "your.email@example.com"})


def validate_identity(identity: str | None) -> str:
    """Return the stripped identity or raise ``EdgarIdentityError`` (unset/blank/no email,
    or still the documentation placeholder)."""
    if identity is None:
        raise _identity_error(f"{EDGAR_IDENTITY_ENV} is not set.")
    cleaned = identity.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise _identity_error(f"{EDGAR_IDENTITY_ENV} is set but blank.")
    emails = _EMAIL_RE.findall(cleaned)
    if not emails:
        raise _identity_error(
            f"{EDGAR_IDENTITY_ENV}={cleaned!r} does not contain an email address."
        )
    if any(email.lower() in PLACEHOLDER_IDENTITY_EMAILS for email in emails):
        raise _identity_error(
            f'{EDGAR_IDENTITY_ENV} is still the documentation placeholder ("{cleaned}"); '
            "replace it with your own name and contact email address."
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
    """Latest 10-Q/10-K matching ``form``: the newest period of report, then the newest filing
    for that period. Amendments only if requested.

    Ranking by period first keeps a late amendment of an older report (e.g. a Part III
    10-K/A filed after the next 10-Q) from displacing the newer quarter; for the same period
    the latest filing wins, so with ``include_amendments`` an amendment replaces its original.
    Filings without a period of report rank below every filing that has one.
    """
    allowed = _allowed_forms(_form_bases(form), include_amendments)
    pool = [c for c in candidates if c.form in allowed]
    return max(
        pool,
        key=lambda c: (c.period_of_report or date.min, c.filing_date, c.accession_number),
        default=None,
    )


def original_filing(
    candidates: Iterable[FilingCandidate], amendment: FilingCandidate
) -> FilingCandidate | None:
    """The original (unamended) filing an amendment amends: same base form and period of
    report, filed on or before the amendment (``None`` for originals or unknown periods)."""
    if not amendment.is_amendment or amendment.period_of_report is None:
        return None
    pool = [
        c
        for c in candidates
        if c.form == amendment.base_form and c.period_of_report == amendment.period_of_report
    ]
    earlier = [c for c in pool if c.filing_date <= amendment.filing_date] or pool
    return max(earlier, key=lambda c: (c.filing_date, c.accession_number), default=None)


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


def _release_anchor(
    current: FilingCandidate, original: FilingCandidate | None
) -> FilingCandidate | None:
    """Filing whose date bounds the earnings-8-K window: the filing itself, the original for
    an amendment, or ``None`` for an amendment whose original is not on file."""
    if not current.is_amendment:
        return current
    return original


def earnings_release_window(
    current: FilingCandidate,
    *,
    lookahead_days: int = EARNINGS_RELEASE_LOOKAHEAD_DAYS,
    original: FilingCandidate | None = None,
) -> tuple[date, date]:
    """Filing-date window for the earnings 8-K: period end .. current filing + lookahead.

    An amendment can be filed months after its original (and after later earnings
    releases), so for an amendment the window is anchored to ``original`` (the amended
    filing: its period end .. its filing date + lookahead); without the original it spans
    ``AMENDMENT_RELEASE_WINDOW_DAYS`` after the period end.
    """
    anchor = _release_anchor(current, original)
    if anchor is None and current.period_of_report is not None:
        start = current.period_of_report
        return start, start + timedelta(days=AMENDMENT_RELEASE_WINDOW_DAYS)
    anchor = anchor or current
    end = anchor.filing_date + timedelta(days=lookahead_days)
    start = (
        anchor.period_of_report
        or current.period_of_report
        or (anchor.filing_date - timedelta(days=EARNINGS_RELEASE_FALLBACK_LOOKBACK_DAYS))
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
    For an amendment the original filing's dates are used (:func:`earnings_release_window`);
    when the original is not on file, the earliest release after the period end wins.
    """
    candidates = list(candidates)
    original = original_filing(candidates, current)
    start, end = earnings_release_window(current, lookahead_days=lookahead_days, original=original)
    allowed = _allowed_forms([EIGHT_K], include_amendments)
    pool = [
        c
        for c in candidates
        if c.form in allowed and "2.02" in c.items and start <= c.filing_date <= end
    ]
    anchor = _release_anchor(current, original)
    if anchor is None and current.period_of_report is None:
        anchor = current  # nothing better to go by
    # An amendment without its original: the first release after the period end.
    reference = anchor.filing_date if anchor is not None else None
    on_or_before = [c for c in pool if reference is not None and c.filing_date <= reference]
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


#: Appended to warnings about snapshots that are re-fetched on the next run (FET-5).
_REFETCH_NOTE = "The next run fetches the statements again."

LabelStatus = Literal["verified", "accepted", "refuted", "unverified"]


@dataclass(frozen=True)
class LabelChoice:
    """Outcome of matching the analyzed filing to a statement column.

    ``status``: ``verified`` (the column holds the values the filing itself reports for its
    period), ``accepted`` (chosen by name only: the values could not be compared),
    ``refuted`` (values were compared and no column holds the filing's period: the statement
    columns are stale or mislabelled), ``unverified`` (no label could be chosen).
    """

    label: str | None
    warnings: list[AnalysisWarning]
    status: LabelStatus


def _same_kind(label: str, form: str) -> bool:
    return label.startswith("FY ") == (form.removesuffix("/A") == "10-K")


def select_fiscal_period_label(
    form: str,
    *,
    dei_label: str | None,
    date_label: str | None,
    available: Sequence[str],
    verify: Callable[[str], bool | None] | None = None,
) -> LabelChoice:
    """Match the analyzed filing to a statement column, by its values whenever possible.

    ``verify(label)`` compares a column with the values the filing itself reports for its
    period: ``True`` (they match), ``False`` (the column holds another period) or ``None``
    (nothing to compare). A column is never accepted just because its name exists when the
    XBRL dei label and the date-derived label disagree: edgartools can label the year-ago
    quarter with the current fiscal label (fiscal years ending late January / early
    February). Without value evidence a conflict resolves to the newer column only when both
    labels exist as columns; otherwise the fiscal period is left unverified.
    """
    conflict = bool(dei_label and date_label and dei_label != date_label)
    ordered = (
        [dei_label, date_label] if form.removesuffix("/A") == "10-K" else [date_label, dei_label]
    )
    options = list(dict.fromkeys(label for label in ordered if label))
    existing = [label for label in options if label in available]
    shown = " / ".join(options) or "none"
    conflict_text = (
        f"XBRL dei fiscal focus says {dei_label} but the period end date implies {date_label}"
    )

    if verify is not None:
        verdicts = {label: verify(label) for label in existing}
        matched = next((label for label in existing if verdicts[label] is True), None)
        if matched is not None:
            warnings = []
            if conflict:
                warnings.append(
                    _warning(
                        "fiscal_period_label_conflict",
                        f"{conflict_text}; the {matched} statement column holds the values the "
                        f"filing reports for its period, so {matched} is used.",
                        "info",
                    )
                )
            return LabelChoice(matched, warnings, "verified")
        others = [c for c in available if c not in existing and _same_kind(c, form)]
        by_value = next((c for c in others if verify(c) is True), None)
        if by_value is not None:
            return LabelChoice(
                by_value,
                [
                    _warning(
                        "fiscal_period_label_conflict",
                        f"Neither candidate label ({shown}) names the statement column that "
                        f"holds the values the filing reports for its period; that column "
                        f"is {by_value}, so {by_value} is used.",
                        "info",
                    )
                ],
                "verified",
            )
        existing = [label for label in existing if verdicts[label] is None]
        if not existing:
            return LabelChoice(None, [], "refuted")

    if not conflict and existing:
        return LabelChoice(existing[0], [], "accepted")
    if conflict and len(existing) > 1:
        newer = min(existing, key=list(available).index)
        warning = _warning(
            "fiscal_period_label_conflict",
            f"{conflict_text}; neither column could be checked against the values the filing "
            f"reports, so the newer column {newer} is used.",
        )
        return LabelChoice(newer, [warning], "accepted")
    if conflict and existing:
        message = (
            f"{conflict_text}, and only {existing[0]} is a statement column. Its values could "
            "not be checked against the filing (it may hold the same quarter of the prior "
            "year), so the fiscal period is left unverified. " + _REFETCH_NOTE
        )
    elif not available:
        message = (
            f"Could not verify the current filing's fiscal period (candidates: {shown}): no "
            "statement columns were fetched. " + _REFETCH_NOTE
        )
    else:
        message = (
            f"Could not match the current filing to a statement column (candidates: {shown}; "
            f"columns: {', '.join(available)}). Metrics fall back to the newest column "
            f"{available[0]}, which may be an earlier period if SEC company facts do not "
            "include this filing yet. " + _REFETCH_NOTE
        )
    return LabelChoice(None, [_warning("fiscal_period_label_unverified", message)], "unverified")


def choose_fiscal_period_label(
    form: str,
    *,
    dei_label: str | None,
    date_label: str | None,
    available: Sequence[str],
    verify: Callable[[str], bool | None] | None = None,
) -> tuple[str | None, list[AnalysisWarning]]:
    """``(label, warnings)`` form of :func:`select_fiscal_period_label`.

    10-Q prefers the date-derived label, 10-K the XBRL dei label, when the two agree or only
    one is known. A refuted match (no column holds the filing's values) is reported as
    ``statement_columns_stale``.
    """
    choice = select_fiscal_period_label(
        form, dei_label=dei_label, date_label=date_label, available=available, verify=verify
    )
    if choice.status != "refuted":
        return choice.label, choice.warnings
    options = " / ".join(dict.fromkeys(x for x in (dei_label, date_label) if x)) or "none"
    return None, [
        _warning(
            "statement_columns_stale",
            f"No statement column holds the values the filing reports for its period "
            f"(candidate labels: {options}); the statement data is stale or mislabelled. "
            + _REFETCH_NOTE,
        )
    ]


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


def _warning(code: str, message: str, severity: WarningSeverity = "warning") -> AnalysisWarning:
    logger.info("[fetcher:%s] %s", code, message)
    return AnalysisWarning(source="fetcher", code=code, message=message, severity=severity)


def _describe(exc: BaseException) -> str:
    """``"KeyError: 'x'"``, or just the class name when the exception has no message."""
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _plain_error(exc: BaseException, max_chars: int = 200) -> str:
    """Plain-English detail for a warning message: the exception's own message (whitespace
    collapsed, capped) or a generic description; never a class name or repr. The full
    exception is logged at INFO level."""
    logger.info("Exception detail: %s", _describe(exc))
    text = " ".join(str(exc).split()) if not isinstance(exc, KeyError) else ""
    if text:
        return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."
    if isinstance(exc, TimeoutError):
        return "the request timed out"
    if isinstance(exc, ConnectionError):
        return "network error"
    if isinstance(exc, OSError):
        return _os_reason(exc)
    return "unexpected error"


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
                f"{name}: duplicate columns ({', '.join(dupes)}) in the edgartools frame; "
                "kept the first of each.",
                "info",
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


def _error_text(exc: BaseException) -> str:
    """Plain-English error detail: the exception message, or its type when it has none."""
    text = str(exc).strip()
    return text if text else type(exc).__name__


def fetch_financial_statements(
    company: Any, *, quarters: int = 8, years: int = 3, check_sums: bool = True
) -> tuple[FinancialStatements, list[AnalysisWarning]]:
    """Quarterly + annual income, balance sheet and cash flow from edgartools company facts.

    Each statement that cannot be fetched becomes ``None`` plus a warning. ``check_sums=False``
    skips the quarterly-vs-annual consistency check (``fetch_analysis_inputs`` runs it after
    reconciling the frames with the reported facts).
    """
    tables: dict[str, StatementTable | None] = {}
    warnings: list[AnalysisWarning] = []
    for attr, method, kind, frequency in _STATEMENT_SPECS:
        periods = quarters if frequency == "quarterly" else years
        name = f"{kind.replace('_', ' ')} {frequency}"
        try:
            df = getattr(company, method)(periods=periods, period=frequency, as_dataframe=True)
        except Exception as exc:
            warnings.append(
                _warning(
                    "statement_fetch_failed",
                    f"{name}: the statement could not be fetched from SEC company facts "
                    f"({_error_text(exc)}). " + _REFETCH_NOTE,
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
                    f"{name}: the edgartools statement could not be converted "
                    f"({_error_text(exc)}). " + _REFETCH_NOTE,
                )
            )
            tables[attr] = None
            continue
        warnings.extend(table_warnings)
        tables[attr] = table
    statements = FinancialStatements(**tables)
    if check_sums:
        warnings.extend(quarterly_sum_warnings(statements))
    return statements, warnings


def quarterly_sum_warnings(
    statements: FinancialStatements, *, max_listed: int = 5
) -> list[AnalysisWarning]:
    """``check_quarterly_sums`` for the income and cash-flow frames, each concept and fiscal
    year reported once (net income appears in both frames)."""
    seen: set[tuple[str, str]] = set()
    warnings: list[AnalysisWarning] = []
    for kind in ("income", "cash_flow"):
        quarterly = getattr(statements, f"{kind}_quarterly")
        annual = getattr(statements, f"{kind}_annual")
        if quarterly is None or annual is None:
            continue
        mismatches = [
            m for m in find_quarterly_annual_mismatches(quarterly, annual) if m[:2] not in seen
        ]
        seen.update(m[:2] for m in mismatches)
        if mismatches:
            warnings.append(_sum_mismatch_warning(quarterly.statement, mismatches, max_listed))
    return warnings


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
    return [_sum_mismatch_warning(quarterly.statement, mismatches, max_listed)]


def _sum_mismatch_warning(
    statement: str, mismatches: Sequence[tuple[str, str, float, float]], max_listed: int
) -> AnalysisWarning:
    listed = "; ".join(
        f"{concept} {fy} (Q1-Q4 sum {total:,.0f} vs {fy_value:,.0f})"
        for concept, fy, total, fy_value in mismatches[:max_listed]
    )
    more = f"; +{len(mismatches) - max_listed} more" if len(mismatches) > max_listed else ""
    return _warning(
        "quarterly_annual_mismatch",
        f"{statement.replace('_', ' ')} statement: quarterly values of {len(mismatches)} row(s) "
        "do not add up to the fiscal-year total, so those quarterly figures may be "
        f"year-to-date or inconsistently tagged in SEC company facts: {listed}{more}.",
    )


# ---------------------------------------------------------------------------
# Statement reconciliation against the reported XBRL facts
# ---------------------------------------------------------------------------
#
# edgartools' standardized multi-period frames are convenient but not always right: for
# fiscal years ending in late January / early February they label every column one fiscal
# year ahead of the filer and drop the newest period (HD, LOW), the annual frame keeps
# pre-split per-share values (ORLY), and some line items metrics needs are dropped (NVDA
# capex, JPM revenue, AAPL marketable securities). The helpers below check the frames against
# the individual XBRL facts (SEC company facts plus the analyzed filing's own XBRL) and repair
# them, never 0-filling anything:
#
# * the current column must hold the values the filing itself reports for its period;
# * a frame whose columns do not hold the periods their labels name (counted from the
#   analyzed period) is rebuilt from the facts, labelled from the filing's own fiscal period;
# * line items missing from a frame are back-filled (discrete quarters = 3-month facts or
#   year-to-date differences; balances = instants at the period end);
# * per-share and share-count values superseded by a later restatement are replaced.

#: Discrete-quarter and fiscal-year durations in days (XBRL end - start). 13/14/16-week
#: quarters, 52/53-week years and calendar periods all fall inside (edgartools: 70-120).
QUARTER_DAYS = (70, 120)
YEAR_DAYS = (350, 380)
#: Six- and nine-month year-to-date periods (their start is a fiscal-year start).
_YTD_DAYS = (150, 300)
_AVG_QUARTER_DAYS = 365.2425 / 4
#: A period end is placed on the label grid only within this fraction of a quarter of a grid
#: point (a fiscal-year-end change shifts later quarter ends by about 0.3).
_MAX_GRID_ERROR = 0.45
#: Tolerance between the submissions period of report and the XBRL context end date.
_PERIOD_END_TOLERANCE_DAYS = 14
#: Relative tolerance when a statement value is compared with a reported fact.
_VALUE_REL_TOL = 0.005
#: Bump when the reconciliation changes: cached snapshots of an older version get their
#: statements re-fetched on the next run (their narrative sections stay cached).
STATEMENTS_VERSION = 3
#: Bounds for the extra periods requested when the analyzed filing is not the newest.
MAX_STATEMENT_QUARTERS = 16
MAX_STATEMENT_YEARS = 6
_EXCLUDED_TAXONOMIES = frozenset({"dei"})


@dataclass(frozen=True)
class FactRecord:
    """One numeric, non-dimensional XBRL fact (SEC company facts or the filing's own XBRL)."""

    concept: str
    value: float
    end: date
    start: date | None = None  # None for instant (balance-sheet) facts
    filed: date = date.min
    accession: str = ""
    label: str | None = None

    @property
    def days(self) -> int | None:
        return None if self.start is None else (self.end - self.start).days


def _make_record(
    concept_name: Any,
    value: Any,
    *,
    start: Any,
    end: Any,
    filed: Any,
    accession: Any,
    label: Any = None,
) -> FactRecord | None:
    """``FactRecord`` (``start=None`` = instant), or ``None`` for unusable facts."""
    prefix, sep, local = str(concept_name or "").strip().partition(":")
    concept = local if sep else prefix
    if not concept or (sep and prefix.lower() in _EXCLUDED_TAXONOMIES):
        return None
    try:
        number = coerce_finite(value)
    except ValueError:
        return None
    end_day, start_day = _as_date(end), _as_date(start)
    if number is None or end_day is None or (start_day is not None and start_day > end_day):
        return None
    return FactRecord(
        concept=concept,
        value=number,
        end=end_day,
        start=start_day,
        filed=_as_date(filed) or date.min,
        accession=str(accession or "").strip(),
        label=str(label).strip() if label else None,
    )


def company_fact_records(company: Any) -> list[FactRecord]:
    """Non-dimensional numeric facts of edgartools ``Company.facts`` (SEC company facts).

    edgartools downloads them to build the statement frames, so this is no extra request.
    ``[]`` when they are unavailable.
    """
    try:
        facts = getattr(company, "facts", None)
        items = list(facts) if facts is not None else []
    except Exception as exc:
        logger.info("SEC company facts unavailable: %s", exc)
        return []
    records: list[FactRecord] = []
    for fact in items:
        if getattr(fact, "dimensions", None):
            continue
        record = _make_record(
            getattr(fact, "concept", None),
            getattr(fact, "numeric_value", None),
            start=getattr(fact, "period_start", None),
            end=getattr(fact, "period_end", None),
            filed=getattr(fact, "filing_date", None),
            accession=getattr(fact, "accession", None),
            label=getattr(fact, "label", None),
        )
        if record is not None:
            records.append(record)
    return records


def xbrl_fact_records(xbrl: Any, *, accession: str, filed: date) -> list[FactRecord]:
    """Non-dimensional numeric facts of one filing's XBRL (edgartools ``XBRL.facts``)."""
    try:
        view = getattr(xbrl, "facts", None)
        rows = view.get_facts() if view is not None else []
    except Exception as exc:
        logger.info("XBRL facts of %s unavailable: %s", accession, exc)
        return []
    records: list[FactRecord] = []
    for row in rows or []:
        if not isinstance(row, Mapping) or row.get("is_nil") or row.get("is_dimensioned"):
            continue
        if any(str(key).startswith("dim_") for key in row):
            continue
        instant = row.get("period_type") == "instant"
        if not instant and not row.get("period_start"):
            continue
        record = _make_record(
            row.get("concept"),
            row.get("numeric_value"),
            start=None if instant else row.get("period_start"),
            end=row.get("period_instant") if instant else row.get("period_end"),
            filed=filed,
            accession=accession,
            label=row.get("label"),
        )
        if record is not None:
            records.append(record)
    return records


class FactPool:
    """Facts indexed by concept and period ``(start, end)`` (``start`` None for instants);
    the facts of one period are ordered by filing date, oldest first."""

    def __init__(self, records: Iterable[FactRecord] = ()) -> None:
        self._index: dict[str, dict[tuple[date | None, date], list[FactRecord]]] = {}
        self._by_accession: dict[str, list[FactRecord]] = {}
        self._labels: dict[str, str] = {}
        for record in records:
            bucket = self._index.setdefault(record.concept, {}).setdefault(
                (record.start, record.end), []
            )
            if any(
                (r.filed, r.accession, r.value) == (record.filed, record.accession, record.value)
                for r in bucket
            ):
                continue  # the same fact from company facts and from the filing's XBRL
            bucket.append(record)
            if record.accession:
                self._by_accession.setdefault(record.accession, []).append(record)
            if record.label:
                self._labels.setdefault(record.concept, record.label)
        for periods in self._index.values():
            for bucket in periods.values():
                bucket.sort(key=lambda r: (r.filed, r.accession))

    def __bool__(self) -> bool:
        return bool(self._index)

    def __contains__(self, concept: object) -> bool:
        return concept in self._index

    def is_instant(self, concept: str) -> bool:
        periods = self._index.get(concept)
        return bool(periods) and all(start is None for start, _ in periods)

    def records(self, concept: str, start: date | None, end: date) -> list[FactRecord]:
        return list(self._index.get(concept, {}).get((start, end), ()))

    def latest(
        self, concept: str, start: date | None, end: date, *, as_of: date | None = None
    ) -> FactRecord | None:
        """The most recently filed fact for the period (filed on/before ``as_of``)."""
        for record in reversed(self._index.get(concept, {}).get((start, end), ())):
            if as_of is None or record.filed <= as_of:
                return record
        return None

    def filed_in(self, accession: str) -> list[FactRecord]:
        return list(self._by_accession.get(accession, ()))

    def duration_periods(self) -> set[tuple[date, date]]:
        return {
            (start, end)
            for periods in self._index.values()
            for start, end in periods
            if start is not None
        }

    def label(self, concept: str) -> str | None:
        return self._labels.get(concept)


@dataclass(frozen=True)
class PeriodAnchor:
    """The analyzed filing's own reporting period and the values it reports for it."""

    start: date
    end: date
    values: dict[str, float]


def find_anchor(
    pool: FactPool, accession: str, form: str, period_of_report: date | None
) -> PeriodAnchor | None:
    """The quarter (10-Q) or fiscal year (10-K) the filing ``accession`` reports, ending at
    its period of report, with the filing's values for it (per-share rows excluded)."""
    low, high = YEAR_DAYS if form.removesuffix("/A") == "10-K" else QUARTER_DAYS
    own = [
        r
        for r in pool.filed_in(accession)
        if r.start is not None
        and low <= (r.end - r.start).days <= high
        and (
            period_of_report is None
            or abs((r.end - period_of_report).days) <= _PERIOD_END_TOLERANCE_DAYS
        )
    ]
    if not own:
        return None
    counts = Counter((r.start, r.end) for r in own)
    start, end = max(counts, key=lambda period: (counts[period], period[1]))
    values: dict[str, float] = {}
    for r in own:
        if (r.start, r.end) == (start, end) and not _PER_SHARE_OR_COUNT_RE.search(r.concept):
            values.setdefault(r.concept, r.value)
    assert start is not None
    return PeriodAnchor(start=start, end=end, values=values)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_VALUE_REL_TOL, abs_tol=1e-9)


def column_agreement(
    table: StatementTable, label: str, expected: Mapping[str, float]
) -> tuple[int, int]:
    """``(matches, mismatches)`` between column ``label`` and ``expected`` (concept -> value);
    the first row of each concept counts, per-share and share-count rows are skipped."""
    matches = mismatches = 0
    seen: set[str] = set()
    for row in table.rows:
        value = row.values.get(label)
        if (
            value is None
            or row.concept in seen
            or row.concept not in expected
            or _PER_SHARE_OR_COUNT_RE.search(row.concept)
        ):
            continue
        seen.add(row.concept)
        if _close(value, expected[row.concept]):
            matches += 1
        else:
            mismatches += 1
    return matches, mismatches


def _verdict(matches: int, mismatches: int) -> bool | None:
    if matches > mismatches:
        return True
    if mismatches > matches:
        return False
    return None


def _grid_index(label: str) -> int | None:
    """One quarter grid for every label: ``"Q3 2026" -> 2026*4+2``; ``"FY 2025"`` -> its Q4."""
    match = PERIOD_LABEL_RE.match(label)
    if not match:
        return None
    year = int(match.group(2))
    return year * 4 + (3 if match.group(1) == "FY" else int(match.group(1)[1]) - 1)


def _quarter_label(index: int) -> str:
    return f"Q{index % 4 + 1} {index // 4}"


@dataclass(frozen=True)
class FiscalCalendar:
    """Fiscal quarters and years found in the facts, labelled by counting quarters from the
    analyzed filing's period (52/53-week calendars and fiscal-year-end changes included)."""

    anchor_index: int
    quarters: dict[int, tuple[date, date]]
    years: dict[int, tuple[date, date]]
    year_starts: tuple[date, ...]

    @classmethod
    def build(cls, pool: FactPool, anchor_label: str, anchor_end: date) -> FiscalCalendar | None:
        anchor_index = _grid_index(anchor_label)
        if anchor_index is None:
            return None

        def place(end: date) -> tuple[int, float]:
            offset = (anchor_end - end).days / _AVG_QUARTER_DAYS
            steps = round(offset)
            return anchor_index - steps, abs(offset - steps)

        periods = pool.duration_periods()
        years: dict[int, tuple[date, date, float]] = {}
        year_starts: set[date] = set()
        for start, end in periods:
            days = (end - start).days
            if YEAR_DAYS[0] <= days <= YEAR_DAYS[1]:
                year_starts.update((start, end + timedelta(days=1)))
                index, error = place(end)
                best = years.get(index // 4)
                if (
                    error <= _MAX_GRID_ERROR
                    and index % 4 == 3
                    and (best is None or error < best[2])
                ):
                    years[index // 4] = (start, end, error)
            elif _YTD_DAYS[0] <= days <= _YTD_DAYS[1]:
                year_starts.add(start)

        # Discrete quarters: reported 3-month periods, then the quarters implied by the
        # year-to-date periods of each fiscal year (e.g. Q4 = 9-month end + 1 .. FY end).
        candidates: dict[tuple[date, date], int] = {}
        for start, end in periods:
            if QUARTER_DAYS[0] <= (end - start).days <= QUARTER_DAYS[1]:
                candidates[(start, end)] = 0
        for fy_start in year_starts:
            ends = sorted(
                end
                for start, end in periods
                if start == fy_start and QUARTER_DAYS[0] <= (end - start).days <= YEAR_DAYS[1]
            )
            for end in ends:
                previous = [
                    e for e in ends if QUARTER_DAYS[0] <= (end - e).days - 1 <= QUARTER_DAYS[1]
                ]
                if previous:
                    e = min(previous, key=lambda e: abs((end - e).days - _AVG_QUARTER_DAYS))
                    candidates.setdefault((e + timedelta(days=1), end), 1)
        quarters: dict[int, tuple[date, date, tuple[int, float]]] = {}
        for (start, end), rank in candidates.items():
            index, error = place(end)
            best = quarters.get(index)
            if error <= _MAX_GRID_ERROR and (best is None or (rank, error) < best[2]):
                quarters[index] = (start, end, (rank, error))
        if not quarters and not years:
            return None
        return cls(
            anchor_index=anchor_index,
            quarters={i: (s, e) for i, (s, e, _) in quarters.items()},
            years={y: (s, e) for y, (s, e, _) in years.items()},
            year_starts=tuple(sorted(year_starts)),
        )

    def period(self, label: str) -> tuple[date, date] | None:
        """``(start, end)`` of the quarter or fiscal year ``label`` names."""
        index = _grid_index(label)
        if index is None:
            return None
        if label.startswith("FY "):
            return self.years.get(index // 4)
        return self.quarters.get(index)

    def is_after_anchor(self, label: str) -> bool:
        index = _grid_index(label)
        return index is not None and index > self.anchor_index

    def labels(self, frequency: str, count: int) -> list[str]:
        """The ``count`` quarters (or fiscal years) ending at the analyzed period, newest first,
        that exist in the facts."""
        if frequency == "quarterly":
            indexes = range(self.anchor_index, self.anchor_index - count, -1)
            return [_quarter_label(i) for i in indexes if i in self.quarters]
        last = self.anchor_index // 4 - (0 if self.anchor_index % 4 == 3 else 1)
        return [f"FY {y}" for y in range(last, last - count, -1) if y in self.years]

    def fiscal_year_start(self, day: date) -> date | None:
        starts = [s for s in self.year_starts if s <= day and (day - s).days <= YEAR_DAYS[1]]
        return max(starts, default=None)


def period_value(
    pool: FactPool,
    calendar: FiscalCalendar,
    concept: str,
    label: str,
    *,
    as_of: date | None = None,
) -> float | None:
    """Value of ``concept`` for the period ``label`` names: the instant at its end, the fact
    for exactly that duration, or (flow quarters only) a year-to-date difference
    (Q2 = 6M - 3M, Q3 = 9M - 6M, Q4 = FY - 9M). Per-share and share counts are never
    differenced. ``None`` when not reported."""
    period = calendar.period(label)
    if period is None or concept not in pool:
        return None
    start, end = period
    if pool.is_instant(concept):
        record = pool.latest(concept, None, end, as_of=as_of)
        return record.value if record is not None else None
    record = pool.latest(concept, start, end, as_of=as_of)
    if record is not None:
        return record.value
    if label.startswith("FY ") or _PER_SHARE_OR_COUNT_RE.search(concept):
        return None
    fy_start = calendar.fiscal_year_start(start)
    if fy_start is None or fy_start >= start:
        return None
    total = pool.latest(concept, fy_start, end, as_of=as_of)
    before = pool.latest(concept, fy_start, start - timedelta(days=1), as_of=as_of)
    if total is None or before is None:
        return None
    return total.value - before.value


def _reported_values(
    pool: FactPool, calendar: FiscalCalendar, concept: str, label: str
) -> list[float]:
    """Every value ever filed for the period (restatements included), else the derived one."""
    period = calendar.period(label)
    if period is None:
        return []
    start: date | None = None if pool.is_instant(concept) else period[0]
    reported = [r.value for r in pool.records(concept, start, period[1])]
    if reported:
        return reported
    derived = period_value(pool, calendar, concept, label)
    return [derived] if derived is not None else []


def stale_columns(table: StatementTable, calendar: FiscalCalendar, pool: FactPool) -> list[str]:
    """Columns (up to the analyzed period) whose values mostly belong to another period."""
    stale: list[str] = []
    for label in table.periods:
        if calendar.is_after_anchor(label) or calendar.period(label) is None:
            continue
        matches = mismatches = 0
        seen: set[str] = set()
        for row in table.rows:
            value = row.values.get(label)
            if (
                value is None
                or row.concept in seen
                or row.concept not in pool
                or _PER_SHARE_OR_COUNT_RE.search(row.concept)
            ):
                continue
            seen.add(row.concept)
            reported = _reported_values(pool, calendar, row.concept, label)
            if not reported:
                continue
            if any(_close(value, r) for r in reported):
                matches += 1
            else:
                mismatches += 1
        if mismatches > matches:
            stale.append(label)
    return stale


def comparison_labels(anchor_label: str) -> list[str]:
    """The columns the analyzed period is compared with: the prior fiscal year for an annual
    label; the previous quarter and the same quarter a year earlier for a quarterly one."""
    index = _grid_index(anchor_label)
    if index is None:
        return []
    if anchor_label.startswith("FY "):
        return [f"FY {index // 4 - 1}"]
    return [_quarter_label(index - 1), _quarter_label(index - 4)]


def missing_comparison_columns(
    table: StatementTable, calendar: FiscalCalendar, anchor_label: str
) -> list[str]:
    """Comparison columns (:func:`comparison_labels`) the frame lacks although the facts
    know that period - e.g. the prior year of a company's first 10-K after it switched from
    40-F/20-F reporting, which edgartools leaves out of the annual frame."""
    return [
        label
        for label in comparison_labels(anchor_label)
        if label not in table.periods and calendar.period(label) is not None
    ]


def _fits(kind: str, pool: FactPool, concept: str) -> bool:
    """Balance sheets hold instants, income statements durations, cash flows both."""
    if kind == "cash_flow":
        return True
    return (kind == "balance_sheet") == pool.is_instant(concept)


def rebuild_table(
    kind: StatementKind,
    frequency: Literal["quarterly", "annual"],
    sources: Sequence[StatementTable | None],
    calendar: FiscalCalendar,
    pool: FactPool,
    *,
    count: int,
    as_of: date | None = None,
) -> StatementTable | None:
    """A statement table built directly from the facts for the ``count`` periods ending at the
    analyzed one. Rows: the concepts of ``sources`` (the edgartools frames of this statement,
    in their order) plus every metrics candidate concept, when reported."""
    labels = calendar.labels(frequency, count)
    names: dict[str, str] = {}
    for table in sources:
        for row in table.rows if table is not None else ():
            names.setdefault(row.concept, row.label)
    for concept in CONCEPT_CANDIDATES.get(kind, ()):
        names.setdefault(concept, pool.label(concept) or concept)
    rows: list[tuple[str, str, dict[str, float | None]]] = []
    for concept, row_label in names.items():
        if concept not in pool or not _fits(kind, pool, concept):
            continue
        values = {
            label: period_value(pool, calendar, concept, label, as_of=as_of) for label in labels
        }
        if any(v is not None for v in values.values()):
            rows.append((concept, row_label, values))
    used = [label for label in labels if any(values[label] is not None for *_, values in rows)]
    if not used:
        return None
    return StatementTable(
        statement=kind,
        frequency=frequency,
        periods=used,
        rows=[
            StatementRow(concept=concept, label=row_label, values={p: values[p] for p in used})
            for concept, row_label, values in rows
        ],
    )


def _item(
    *concepts: str, blocked_by: Sequence[str] = ()
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return concepts, (*concepts, *blocked_by)


_CASH_CONCEPTS = ("CashAndCashEquivalentsAtCarryingValue", "Cash")
_COMBINED_CASH = ("CashCashEquivalentsAndShortTermInvestments",)
_LT_DEBT_TOTAL_CONCEPTS = (
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
)
_LT_DEBT_NONCURRENT_CONCEPTS = ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations")
_LT_DEBT_CURRENT_CONCEPTS = ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent")
_BORROWING_CONCEPTS = (
    "ShortTermBorrowings",
    "NotesAndLoansPayableCurrent",
    "LoansPayableCurrent",
    "CommercialPaper",
    "OtherShortTermBorrowings",
)

#: Line items metrics reads, as ``(concepts filled in this order, concepts whose presence
#: means the item is already provided)``. An item is back-filled only where none of its
#: blocking concepts has a value, so a fill never shadows a line item edgartools provides
#: (alternatives such as total vs non-current long-term debt block each other). Concepts are
#: kept only while ``metrics.CONCEPT_CANDIDATES`` lists them; a candidate not listed here
#: becomes its own item.
_LINE_ITEMS: dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]] = {
    "income": (
        _item(
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
            "SalesRevenueServicesNet",
            "RevenuesNetOfInterestExpense",
        ),
        _item("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
        _item("GrossProfit"),
        _item("OperatingIncomeLoss"),
        _item("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        _item("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"),
        _item(
            "NetIncomeLossAvailableToCommonStockholdersDiluted",
            "NetIncomeLossAvailableToCommonStockholdersBasic",
        ),
        _item(
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
        ),
        _item("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
    ),
    "balance_sheet": (
        _item(*_COMBINED_CASH, blocked_by=_CASH_CONCEPTS),
        _item(*_CASH_CONCEPTS, blocked_by=_COMBINED_CASH),
        _item(
            "ShortTermInvestments",
            "MarketableSecuritiesCurrent",
            "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
            "DebtSecuritiesCurrent",
            "AvailableForSaleSecuritiesCurrent",
            "HeldToMaturitySecuritiesCurrent",
            "OtherShortTermInvestments",
            blocked_by=_COMBINED_CASH,
        ),
        _item(*_LT_DEBT_TOTAL_CONCEPTS, blocked_by=_LT_DEBT_NONCURRENT_CONCEPTS),
        _item(*_LT_DEBT_NONCURRENT_CONCEPTS, blocked_by=_LT_DEBT_TOTAL_CONCEPTS),
        _item(*_LT_DEBT_CURRENT_CONCEPTS, blocked_by=("DebtCurrent",)),
        _item(*_BORROWING_CONCEPTS),
        _item("DebtCurrent", blocked_by=(*_LT_DEBT_CURRENT_CONCEPTS, *_BORROWING_CONCEPTS)),
        _item("AssetsCurrent"),
        _item("LiabilitiesCurrent"),
        _item(
            "AccountsReceivableNetCurrent",
            "ReceivablesNetCurrent",
            "AccountsNotesAndLoansReceivableNetCurrent",
        ),
        _item("InventoryNet"),
    ),
    "cash_flow": (
        _item(
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ),
        _item(
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "PaymentsForCapitalImprovements",
        ),
        _item("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
        _item("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
        _item("PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity"),
    ),
}
#: Never back-filled: metrics reads it only as a last resort (current + non-current notes).
_NEVER_BACKFILL = frozenset({"NotesAndLoansPayable"})


def _backfill_items(kind: str) -> list[tuple[tuple[str, ...], frozenset[str]]]:
    candidates = [c for c in CONCEPT_CANDIDATES.get(kind, ()) if c not in _NEVER_BACKFILL]
    order = {concept: i for i, concept in enumerate(candidates)}
    items: list[tuple[tuple[str, ...], frozenset[str]]] = []
    covered: set[str] = set()
    for members, blockers in _LINE_ITEMS.get(kind, ()):
        kept = tuple(sorted((c for c in members if c in order), key=order.__getitem__))
        if kept:
            items.append((kept, frozenset(blockers)))
            covered.update(kept)
    items.extend(((c,), frozenset({c})) for c in candidates if c not in covered)
    return items


def backfill_table(
    table: StatementTable, calendar: FiscalCalendar, pool: FactPool, *, as_of: date | None = None
) -> tuple[StatementTable, list[tuple[str, str]]]:
    """Fill line items metrics needs that the frame lacks for a column (``(concept, label)``
    pairs filled). Values come from the facts for exactly that column's period."""
    present: dict[str, set[str]] = {}
    for row in table.rows:
        present.setdefault(row.concept, set()).update(
            p for p, v in row.values.items() if v is not None
        )
    added: dict[str, dict[str, float]] = {}
    filled: list[tuple[str, str]] = []
    for members, blockers in _backfill_items(table.statement):
        for label in table.periods:
            if calendar.period(label) is None or any(
                label in present.get(c, ()) or label in added.get(c, {}) for c in blockers
            ):
                continue
            for concept in members:
                if concept not in pool or not _fits(table.statement, pool, concept):
                    continue
                value = period_value(pool, calendar, concept, label, as_of=as_of)
                if value is not None:
                    added.setdefault(concept, {})[label] = value
                    filled.append((concept, label))
                    break
    if not added:
        return table, []
    rows: list[StatementRow] = []
    for row in table.rows:
        extra = added.pop(row.concept, None)
        if extra:
            values = {
                p: (row.values.get(p) if row.values.get(p) is not None else extra.get(p))
                for p in table.periods
            }
            row = StatementRow(concept=row.concept, label=row.label, values=values)
        rows.append(row)
    for concept, extra in added.items():
        rows.append(
            StatementRow(
                concept=concept,
                label=f"{pool.label(concept) or concept} (from SEC company facts)",
                values={p: extra.get(p) for p in table.periods},
            )
        )
    return table.model_copy(update={"rows": rows}), filled


def restate_per_share(
    table: StatementTable, calendar: FiscalCalendar, pool: FactPool, *, as_of: date | None = None
) -> tuple[StatementTable, list[tuple[str, str, float, float]]]:
    """Replace per-share / share-count values that a later filing restated (stock splits).

    A value is replaced only when it equals a superseded filing of exactly that period and
    differs from the latest one (filed on/before ``as_of``), so values edgartools already
    split-adjusted itself are left alone. Returns ``(concept, label, old, new)`` changes.
    """
    changes: list[tuple[str, str, float, float]] = []
    rows: list[StatementRow] = []
    for row in table.rows:
        if not _PER_SHARE_OR_COUNT_RE.search(row.concept) or row.concept not in pool:
            rows.append(row)
            continue
        values = dict(row.values)
        for label, value in row.values.items():
            period = calendar.period(label)
            if value is None or period is None:
                continue
            start = None if pool.is_instant(row.concept) else period[0]
            filed = [
                r
                for r in pool.records(row.concept, start, period[1])
                if as_of is None or r.filed <= as_of
            ]
            if len(filed) < 2 or _close(value, filed[-1].value):
                continue
            if any(_close(value, r.value) for r in filed[:-1]):
                values[label] = filed[-1].value
                changes.append((row.concept, label, value, filed[-1].value))
        rows.append(
            row
            if values == row.values
            else StatementRow(concept=row.concept, label=row.label, values=values)
        )
    if not changes:
        return table, []
    return table.model_copy(update={"rows": rows}), changes


@dataclass
class StatementResolution:
    """Reconciled statements, the analyzed filing's verified column label and each column's
    period end (used to label the comparable filings)."""

    statements: FinancialStatements
    label: str | None
    label_status: LabelStatus
    period_ends: dict[str, date]
    warnings: list[AnalysisWarning]
    provisional: bool


def _statement_name(kind: str, frequency: str) -> str:
    return f"{kind.replace('_', ' ')} {frequency}"


def _has_missing_table(statements: FinancialStatements) -> bool:
    return any(getattr(statements, attr) is None for attr, *_ in _STATEMENT_SPECS)


def _verification_table(statements: FinancialStatements, frequency: str) -> StatementTable | None:
    for kind in ("income", "cash_flow"):
        table = getattr(statements, f"{kind}_{frequency}")
        if table is not None and table.periods:
            return table
    return None


def _fmt_number(value: float) -> str:
    return f"{value:,.2f}" if abs(value) < 1000 else f"{value:,.0f}"


def _fmt_pairs(pairs: Sequence[tuple[str, str]], max_listed: int = 6) -> str:
    by_concept: dict[str, list[str]] = {}
    for concept, label in pairs:
        by_concept.setdefault(concept, []).append(label)
    parts = [f"{c} ({', '.join(labels)})" for c, labels in by_concept.items()]
    more = f"; +{len(parts) - max_listed} more" if len(parts) > max_listed else ""
    return "; ".join(parts[:max_listed]) + more


def reconcile_statements(
    statements: FinancialStatements,
    *,
    form: str,
    period_of_report: date | None,
    dei_label: str | None,
    date_label: str | None,
    pool: FactPool,
    accession: str,
    as_of: date | None = None,
    quarters: int = 8,
    years: int = 3,
) -> StatementResolution:
    """Verify, repair and label the edgartools frames against the reported XBRL facts.

    1. The analyzed filing's own facts for its period (the anchor) decide which column is
       current (:func:`select_fiscal_period_label` with a value verifier).
    2. When no column holds the filing's period, all six tables are rebuilt from the facts,
       labelled from the filing's dei fiscal period (else the date-derived label).
    3. Otherwise each table whose columns hold other periods than their labels name, that
       lacks the analyzed period, or that edgartools could not provide is rebuilt; the
       others get missing line items back-filled and restated per-share values replaced.
    Without facts (or an anchor) the frames are kept as fetched, matched by name only.
    """
    base = form.removesuffix("/A")
    analyzed = "annual" if base == "10-K" else "quarterly"
    anchor = find_anchor(pool, accession, base, period_of_report) if pool else None
    reference = _verification_table(statements, analyzed)
    verify: Callable[[str], bool | None] | None = None
    if anchor is not None and reference is not None:
        values, table = anchor.values, reference

        def verify(label: str) -> bool | None:
            return _verdict(*column_agreement(table, label, values))

    choice = select_fiscal_period_label(
        form,
        dei_label=dei_label,
        date_label=date_label,
        available=_statement_periods(statements, base),
        verify=verify,
    )
    warnings = list(choice.warnings)
    # No column holds the filing's period, but the filing's own facts are at hand: rebuild.
    rebuild_all = choice.status in ("refuted", "unverified") and anchor is not None
    anchor_label = (dei_label or date_label) if rebuild_all else choice.label
    calendar = (
        FiscalCalendar.build(pool, anchor_label, anchor.end)
        if anchor is not None and anchor_label is not None
        else None
    )
    if calendar is None:
        # Nothing to reconcile against (company facts lag the filing and its XBRL could not
        # be read): the frames are kept as fetched, matched by name only.
        label = None if rebuild_all else choice.label
        if rebuild_all:
            warnings.append(_stale_warning(dei_label, date_label))
        warnings.extend(quarterly_sum_warnings(statements))
        return StatementResolution(
            statements=statements,
            label=label,
            label_status="refuted" if rebuild_all else choice.status,
            period_ends={},
            warnings=warnings,
            provisional=label is None or _has_missing_table(statements),
        )
    assert anchor is not None and anchor_label is not None

    tables: dict[str, StatementTable | None] = {}
    rebuilt: list[str] = []
    notes: list[AnalysisWarning] = []
    for attr, _method, kind, frequency in _STATEMENT_SPECS:
        frame: StatementTable | None = getattr(statements, attr)
        name = _statement_name(kind, frequency)
        reason: str | None = None
        needed: list[str] = []  # comparison columns the rebuilt table must add
        if rebuild_all:
            reason = "all"
        elif frame is None:
            reason = "not available from edgartools"
        elif frequency == analyzed and anchor_label not in frame.periods:
            reason = f"no {anchor_label} column"
        else:
            stale = stale_columns(frame, calendar, pool)
            if stale:
                reason = f"its {', '.join(stale)} column(s) hold other periods' values"
            elif frequency == analyzed:
                needed = [
                    label
                    for label in missing_comparison_columns(frame, calendar, anchor_label)
                    # quarterly balance sheets have no Q4 column by design: metrics read the
                    # fiscal-year-end balance from the annual balance sheet instead
                    if not (kind == "balance_sheet" and label.startswith("Q4 "))
                ]
                if needed:
                    reason = f"no {', '.join(needed)} column"
        if reason is not None:
            sources = [getattr(statements, a) for a, _m, k, _f in _STATEMENT_SPECS if k == kind]
            table = rebuild_table(
                kind,
                frequency,
                sources,
                calendar,
                pool,
                count=quarters if frequency == "quarterly" else years,
                as_of=as_of,
            )
            usable = table is not None and (frequency != analyzed or anchor_label in table.periods)
            if usable and needed:
                # Only worth it when the facts really hold a missing comparison period.
                assert table is not None
                usable = any(label in table.periods for label in needed)
            if usable:
                tables[attr] = table
                rebuilt.append(name if reason == "all" else f"{name} ({reason})")
                continue
            if not needed:
                tables[attr] = frame
                continue
        assert frame is not None
        frame, filled = backfill_table(frame, calendar, pool, as_of=as_of)
        if filled:
            notes.append(
                _warning(
                    "concept_filled_from_facts",
                    f"{name}: line items missing from the standardized statement were filled "
                    f"from SEC company facts for exactly those periods: {_fmt_pairs(filled)}.",
                    "info",
                )
            )
        frame, restated = restate_per_share(frame, calendar, pool, as_of=as_of)
        if restated:
            listed = "; ".join(
                f"{concept} {label} {_fmt_number(old)} -> {_fmt_number(new)}"
                for concept, label, old, new in restated[:6]
            )
            more = f"; +{len(restated) - 6} more" if len(restated) > 6 else ""
            notes.append(
                _warning(
                    "per_share_restated",
                    f"{name}: per-share and share-count values were replaced with the latest "
                    "restated figures so every period is on the same basis (for example after "
                    f"a stock split): {listed}{more}.",
                    "info",
                )
            )
        tables[attr] = frame

    source = FinancialStatements.model_fields["source"].default
    if rebuilt or notes:
        source += "; reconciled with the reported XBRL facts"
    if rebuilt:
        source += (
            " (rebuilt from the facts: " + ", ".join(r.split(" (", 1)[0] for r in rebuilt) + ")"
        )
    result = FinancialStatements(**tables, source=source)
    label: str | None = anchor_label
    if anchor_label not in _statement_periods(result, base):
        label = None
        warnings.append(_stale_warning(dei_label, date_label))
    elif rebuild_all:
        warnings.append(_rebuilt_warning(dei_label, date_label, anchor, anchor_label, statements))
    elif rebuilt:
        warnings.append(
            _warning(
                "statements_rebuilt_from_facts",
                "Some standardized statements from SEC company facts were rebuilt from the "
                f"individual reported XBRL facts: {'; '.join(rebuilt)}.",
                "info",
            )
        )
    warnings.extend(notes)
    warnings.extend(quarterly_sum_warnings(result))
    period_ends: dict[str, date] = {}
    for attr, *_ in _STATEMENT_SPECS:
        table = getattr(result, attr)
        for column in table.periods if table is not None else ():
            period = calendar.period(column)
            if period is not None:
                period_ends[column] = period[1]
    status: LabelStatus = "refuted" if label is None else choice.status
    if label is not None and rebuild_all:
        status = "verified"  # the rebuilt column is the filing's own reported period
    return StatementResolution(
        statements=result,
        label=label,
        label_status=status,
        period_ends=period_ends,
        warnings=warnings,
        provisional=label is None or _has_missing_table(result),
    )


def _stale_warning(dei_label: str | None, date_label: str | None) -> AnalysisWarning:
    candidates = " / ".join(dict.fromkeys(x for x in (dei_label, date_label) if x)) or "none"
    return _warning(
        "statement_columns_stale",
        "No statement column holds the values the filing reports for its period "
        f"(candidate labels: {candidates}), and the statements could not be rebuilt from the "
        "reported XBRL facts; the fiscal period is left unverified and current-period "
        "metrics may describe another period. " + _REFETCH_NOTE,
    )


def _rebuilt_warning(
    dei_label: str | None,
    date_label: str | None,
    anchor: PeriodAnchor,
    label: str,
    original: FinancialStatements,
) -> AnalysisWarning:
    annual = label.startswith("FY ")
    candidates = [x for x in dict.fromkeys((dei_label, date_label)) if x]
    available = set(_statement_periods(original, "10-K" if annual else "10-Q"))
    existing = [x for x in candidates if x in available]
    period = f"the {'fiscal year' if annual else 'quarter'} ended {anchor.end}"
    if existing:
        why = (
            f"the {' / '.join(existing)} column of the standardized statements holds another "
            "period's values (edgartools labels this filer's fiscal periods differently)"
        )
    else:
        why = "the standardized statements from SEC company facts have no column for it yet"
    conflict = (
        f" XBRL dei fiscal focus says {dei_label} but the period end date implies {date_label}; "
        f"the filing's own fiscal period {label} is used."
        if dei_label and date_label and dei_label != date_label
        else ""
    )
    return _warning(
        "statements_rebuilt_from_facts",
        f"The filing reports {period}, but {why}. All statements were rebuilt from the "
        f"individual reported XBRL facts and labelled from the filing's period ({label})."
        + conflict,
        "info",
    )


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
    #: Statement column label -> period end date (labels the comparable filings).
    period_ends: dict[str, date] = Field(default_factory=dict)
    #: True when a statement could not be fetched or the fiscal period is unverified: the next
    #: run builds the snapshot again (cached narrative sections and releases are reused).
    provisional: bool = False
    statements_version: int = 0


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


def _os_reason(exc: OSError) -> str:
    """Plain-English reason for a file-system error, e.g. ``"permission denied"``."""
    text = (exc.strerror or "").strip()
    return text[:1].lower() + text[1:] if text else "file system error"


def _join_reasons(reasons: Iterable[str], max_listed: int = 3) -> str:
    distinct = list(dict.fromkeys(reasons))
    more = f"; +{len(distinct) - max_listed} other reason(s)" if len(distinct) > max_listed else ""
    return "; ".join(distinct[:max_listed]) + more


def _files(count: int) -> str:
    return f"{count} cache file" + ("" if count == 1 else "s")


class FilingCache:
    """``{directory}/{accession_number}.json`` store with validation and atomic writes.

    Unusable files are ignored (the data is fetched again) and failed writes are skipped.
    Neither is reported per file: they are recorded in ``read_problems`` / ``write_problems``
    (file name -> plain-English reason) and summarized by :meth:`problems_warning` in one
    info-severity warning per run (local cache trouble never changes the analysis).
    """

    def __init__(self, directory: Path, *, read_enabled: bool = True) -> None:
        self.directory = directory
        self.read_enabled = read_enabled
        self.read_problems: dict[str, str] = {}
        self.write_problems: dict[str, str] = {}

    def path_for(self, accession_number: str) -> Path:
        return self.directory / f"{accession_number}.json"

    def _ignore(self, path: Path, reason: str) -> None:
        logger.info("Ignoring cache file %s: %s", path, reason)
        self.read_problems[path.name] = reason

    def load(
        self,
        accession_number: str,
        kind: Literal["filing_sections", "earnings_release"],
        warnings: list[AnalysisWarning] | None = None,
    ) -> CacheEntry | None:
        """Valid entry or ``None``. Unreadable, corrupt or version-mismatched files are
        ignored (the caller refetches) and recorded in ``read_problems``; ``warnings`` is
        accepted for backward compatibility and left untouched."""
        if not self.read_enabled:
            return None
        path = self.path_for(accession_number)
        try:
            if not path.is_file():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            self._ignore(path, f"could not be read: {_os_reason(exc)}")
            return None
        except UnicodeDecodeError:
            self._ignore(path, "not valid UTF-8 text")
            return None
        except json.JSONDecodeError:
            self._ignore(path, "not valid JSON")
            return None
        if not isinstance(raw, dict) or raw.get("format") != CACHE_FORMAT:
            self._ignore(path, "not an analyzer cache file")
            return None
        if (raw.get("cache_version"), raw.get("models_schema_version")) != (
            CACHE_VERSION,
            SCHEMA_VERSION,
        ):
            self._ignore(path, "written by a different version of the analyzer")
            return None
        try:
            entry = CacheEntry.model_validate(raw)
        except ValidationError:
            self._ignore(path, "unexpected content")
            return None
        payload_ok = (
            entry.filing_sections is not None
            if kind == "filing_sections"
            else entry.earnings_release is not None
        )
        if entry.accession_number != accession_number or entry.kind != kind or not payload_ok:
            self._ignore(path, "holds data for a different filing")
            return None
        return entry

    def save(self, entry: CacheEntry, warnings: list[AnalysisWarning] | None = None) -> bool:
        """Write ``entry`` atomically; ``False`` (recorded in ``write_problems``) on failure.
        ``warnings`` is accepted for backward compatibility and left untouched."""
        path = self.path_for(entry.accession_number)
        try:
            _atomic_write_text(path, entry.model_dump_json(indent=2))
        except OSError as exc:
            logger.info("Could not write cache file %s: %s", path, exc)
            self.write_problems[path.name] = _os_reason(exc)
            return False
        self.write_problems.pop(path.name, None)
        return True

    def problems_warning(self) -> AnalysisWarning | None:
        """One info warning summarizing the run's cache problems (``None`` when there were
        none). Messages carry counts and plain-English reasons, never OS error reprs."""
        parts: list[str] = []
        if self.write_problems:
            count = len(self.write_problems)
            parts.append(
                f"{_files(count)} could not be written "
                f"({_join_reasons(self.write_problems.values())}), so the next run downloads "
                "that data from SEC EDGAR again"
            )
        if self.read_problems:
            count = len(self.read_problems)
            parts.append(
                f"{_files(count)} could not be used "
                f"({_join_reasons(self.read_problems.values())}) and "
                + ("was" if count == 1 else "were")
                + " fetched again from SEC EDGAR"
            )
        if not parts:
            return None
        return _warning(
            "cache_problems",
            f"Local cache {self.directory}: " + "; ".join(parts) + ". The analysis is not "
            "affected.",
            "info",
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
                    f"{label}: edgartools could not parse the filing ({_plain_error(exc)}). "
                    "The next run tries again.",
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
                    f"{label}: the Risk Factors / MD&A sections could not be extracted "
                    f"({_plain_error(exc)}). The next run tries again.",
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
                f"{label}: the list of exhibits could not be downloaded ({_plain_error(exc)}); "
                "the press release is retried on the next run.",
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
                    f"{label}: the press-release exhibit {exhibit} could not be downloaded "
                    f"({_plain_error(exc)}); it is retried on the next run.",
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
                    f"{label}: the 8-K body text could not be downloaded ({_plain_error(exc)}).",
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


#: Leading bytes of document formats that are not plain text.
_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"%PDF", "it is a PDF document"),
    (b"PK\x03\x04", "it is a ZIP-based document such as a Word .docx file"),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "it is a legacy Microsoft Office document"),
    (b"{\\rtf", "it is an RTF document"),
    (b"\x7fELF", "it is a program file"),
)
#: Share of undecodable or control characters above which a file is treated as binary
#: (stray Windows-1252 quotes in an otherwise UTF-8 transcript stay far below it).
_BINARY_CHAR_RATIO = 0.10
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


def decode_transcript_bytes(raw: bytes) -> tuple[str, str | None]:
    """``(text, problem)``: the decoded transcript, and why it is not plain text (``None``
    when it is). UTF-8 with undecodable bytes replaced; UTF-16 when it has a byte-order mark.
    """
    for signature, reason in _BINARY_SIGNATURES:
        if raw.startswith(signature):
            return "", reason
    if raw.startswith(_UTF16_BOMS):
        text = raw.decode("utf-16", errors="replace")
    elif b"\x00" in raw:
        return "", "it contains binary data"
    else:
        text = raw.decode("utf-8", errors="replace")
    text = text.lstrip("\ufeff")
    if text:
        odd = sum(1 for ch in text if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t\n\r\f\v"))
        if odd / len(text) > _BINARY_CHAR_RATIO:
            return "", "it contains binary data"
    return text, None


def _transcript_files(transcripts_dir: Path, ticker: str) -> list[Path]:
    """Non-empty ``.txt``/``.md`` files in ``{transcripts_dir}/{TICKER}/``, newest first."""
    directory = _ticker_dir(transcripts_dir, ticker.strip().upper())
    if directory is None:
        return []
    found: list[tuple[int, str, Path]] = []
    for path in directory.iterdir():
        if path.name.startswith(".") or path.suffix.lower() not in TRANSCRIPT_SUFFIXES:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        if not path.is_file() or stat.st_size == 0:
            continue
        found.append((stat.st_mtime_ns, path.name, path))
    return [path for *_, path in sorted(found, reverse=True)]


def _read_transcript(path: Path) -> tuple[str, str | None]:
    """``(text, problem)`` for a transcript file (``problem`` when it is unusable)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return "", f"it could not be read: {_os_reason(exc)}"
    text, problem = decode_transcript_bytes(raw)
    if problem is None and not text.strip():
        problem = "it is empty"
    return text, problem


def skipped_transcripts(transcripts_dir: Path, ticker: str) -> list[tuple[Path, str]]:
    """Auto-discovery candidates that are not usable plain text, with the reason."""
    skipped = []
    for path in _transcript_files(transcripts_dir, ticker):
        _text, problem = _read_transcript(path)
        if problem is not None:
            skipped.append((path, problem))
    return skipped


def find_latest_transcript(transcripts_dir: Path, ticker: str) -> Path | None:
    """Newest non-empty plain-text ``.txt``/``.md`` in ``{transcripts_dir}/{TICKER}/`` by
    mtime. Files that are not plain text (a PDF or Word file renamed to ``.txt``, binary
    data) are skipped with a logged reason."""
    for path in _transcript_files(Path(transcripts_dir), ticker):
        _text, problem = _read_transcript(path)
        if problem is None:
            return path
        logger.info("Skipping transcript %s: %s", path, problem)
    return None


def _convert_hint(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return f" (for example with `pdftotext {path.name} {path.stem}.txt`)"
    return ""


def load_transcript(
    ticker: str,
    *,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    explicit_path: Path | None = None,
    max_chars: int = TRANSCRIPT_MAX_CHARS,
) -> Transcript | None:
    """Explicit path wins; else the newest plain-text ``.txt``/``.md`` in
    ``{transcripts_dir}/{TICKER}/`` by modification time; ``None`` if there is none.

    An explicit path that is missing, not a ``.txt``/``.md`` file, unreadable, empty or not
    plain text (PDF, Word, binary data) raises :class:`InputError`; such auto-discovered
    files are skipped. Text is read as UTF-8 (undecodable bytes replaced; UTF-16 with a
    byte-order mark is decoded) and capped at ``max_chars`` (``truncated=True``).
    Transcripts are local files and are never cached.
    """
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.exists():
            raise InputError(f"Transcript file not found: {path}")
        if not path.is_file():
            raise InputError(f"Transcript path is not a file: {path}")
        if path.suffix.lower() not in TRANSCRIPT_SUFFIXES:
            kind = f"a {path.suffix.lower()} file" if path.suffix else "a file without extension"
            raise InputError(
                f"Transcript must be a plain-text .txt or .md file, but {path} is {kind}. "
                f"Convert it to text first{_convert_hint(path)} and pass the .txt/.md file."
            )
        text, problem = _read_transcript(path)
        if problem == "it is empty":
            raise InputError(f"Transcript file is empty: {path}")
        if problem is not None:
            raise InputError(
                f"Transcript file {path} is not usable: {problem}. Save the transcript as "
                "plain text (.txt or .md) and pass that file instead."
            )
        source: Literal["explicit", "auto_discovered"] = "explicit"
    else:
        found = find_latest_transcript(Path(transcripts_dir), ticker)
        if found is None:
            return None
        path = found
        text, problem = _read_transcript(path)
        if problem is not None:  # changed since discovery
            logger.info("Skipping transcript %s: %s", path, problem)
            return None
        source = "auto_discovered"
    text, truncated = cap_text(text, max_chars)
    if truncated:
        logger.info("Transcript %s truncated to %d characters", path, max_chars)
    return Transcript(path=str(path), text=text, source=source, truncated=truncated)


_QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_HINT_QUARTER_RES = (
    re.compile(r"(?<![a-z])q([1-4])(?!\d)"),  # Q3_2026, 2026Q3, q3fy26
    re.compile(r"(?<![a-z0-9])([1-4])q(?![a-z])"),  # 3Q26, 3Q-2026
)
_HINT_WORD_QUARTER_RE = re.compile(r"(first|second|third|fourth)[\s_\-]*quarter")
_HINT_YEAR_RES = (
    re.compile(r"(?<!\d)(20\d\d)(?!\d)"),  # 2026, 2026-11-04
    re.compile(r"(?:fy|q[1-4]|[1-4]q)[\s_\-']?(\d\d)(?!\d)"),  # FY26, Q3'26, 3Q26
)


def transcript_period_hints(name: str) -> tuple[set[int], set[int]]:
    """Fiscal quarters and years a transcript file name refers to, e.g.
    ``"ACME_Q2_2026_call.txt" -> ({2}, {2026})``; ``(set(), set())`` without hints."""
    stem = Path(name).stem.lower()
    quarters = {int(m.group(1)) for rx in _HINT_QUARTER_RES for m in rx.finditer(stem)}
    quarters |= {_QUARTER_WORDS[m.group(1)] for m in _HINT_WORD_QUARTER_RE.finditer(stem)}
    years: set[int] = set()
    for rx in _HINT_YEAR_RES:
        for m in rx.finditer(stem):
            value = int(m.group(1))
            years.add(value if value >= 100 else 2000 + value)
    return quarters, years


def transcript_staleness(
    path: str | Path,
    *,
    modified: date | None,
    period_of_report: date | None,
    fiscal_label: str | None,
    filing_date: date | None = None,
) -> list[str]:
    """Reasons an auto-discovered transcript may belong to another quarter (empty: none).

    * modified before the analyzed period even ended (a call happens after the quarter);
    * its file name names another fiscal quarter or year than ``fiscal_label`` (``Qn YYYY``;
      ``FY YYYY`` matches Q4 or FY). The calendar years of the period end and of the filing
      are accepted too, since file names often use calendar rather than fiscal years.
    """
    reasons: list[str] = []
    quarters, years = transcript_period_hints(Path(path).name)
    match = PERIOD_LABEL_RE.match(fiscal_label or "")
    expected_quarter: int | None = None
    accepted_years: set[int] = set()
    if match:
        expected_quarter = 4 if match.group(1) == "FY" else int(match.group(1)[1])
        accepted_years.add(int(match.group(2)))
    for day in (period_of_report, filing_date):
        if day is not None:
            accepted_years.add(day.year)
    named: list[str] = []
    if quarters and expected_quarter is not None and expected_quarter not in quarters:
        named.append("/".join(f"Q{q}" for q in sorted(quarters)))
    if years and accepted_years and not years & accepted_years:
        named.append("/".join(str(y) for y in sorted(years)))
    if named:
        reasons.append(f"its file name refers to {' '.join(named)}")
    if modified is not None and period_of_report is not None and modified < period_of_report:
        reasons.append(f"it was last modified on {modified.isoformat()}, before that period ended")
    return reasons


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _edgar_company(ticker: str) -> Any:
    from edgar import Company

    return Company(ticker)


def normalize_ticker(ticker: str) -> str:
    """Upper-cased, validated ticker (the cache directory is ``fs_safe_component`` of it).

    Raises :class:`InputError` (a usage error, checked before any SEC request) when the
    symbol is malformed.
    """
    symbol = (ticker or "").strip().upper()
    if not _TICKER_RE.match(symbol):
        shown = " ".join((ticker or "").split()) or "(empty)"
        raise InputError(
            f'Invalid ticker "{shown}": use 1-12 letters or digits, optionally with "." or '
            '"-" (for example AMD or BRK-B), and no spaces.'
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
                    f"The full SEC filing history could not be loaded ({_plain_error(exc)}); "
                    "older comparable filings may be missing.",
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


@dataclass(frozen=True)
class _FilingLabels:
    """What the analyzed filing says about its own fiscal period, plus its XBRL facts."""

    dei_label: str | None
    date_label: str | None
    records: list[FactRecord]


def _analyzed_filing_labels(run: _Run, current: FilingCandidate) -> _FilingLabels:
    """dei and date-derived fiscal labels and the XBRL facts of the analyzed filing."""
    dei_label: str | None = None
    fye_month: int | None = None
    records: list[FactRecord] = []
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
            records = xbrl_fact_records(
                xbrl, accession=current.accession_number, filed=current.filing_date
            )
        except Exception as exc:
            logger.info("XBRL lookup for %s failed: %s", current.accession_number, exc)
    if fye_month is None:
        fye_month = infer_fiscal_year_end_month(run.candidates)
    date_label = derive_fiscal_period_label(current.form, current.period_of_report, fye_month)
    return _FilingLabels(dei_label=dei_label, date_label=date_label, records=records)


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


def label_for_period_end(
    period_ends: Mapping[str, date],
    period_of_report: date | None,
    *,
    annual: bool,
    tolerance_days: int = 10,
) -> str | None:
    """The statement column (FY or quarter) whose period ends nearest ``period_of_report``."""
    if period_of_report is None:
        return None
    best: tuple[int, str] | None = None
    for label, end in period_ends.items():
        if label.startswith("FY ") != annual:
            continue
        distance = abs((end - period_of_report).days)
        if distance <= tolerance_days and (best is None or distance < best[0]):
            best = (distance, label)
    return best[1] if best else None


def _prior_label(run: _Run, candidate: FilingCandidate, analysis: CachedAnalysis) -> str | None:
    """Statement column holding a comparable filing's period: matched by period end date
    when the column periods are known (reconciled statements), else date-derived (only for a
    column whose period is unknown; :func:`check_label_consistency` guards the result)."""
    if analysis.period_ends:
        matched = label_for_period_end(
            analysis.period_ends,
            candidate.period_of_report,
            annual=candidate.base_form == "10-K",
        )
        if matched is not None:
            return matched
    label = derive_fiscal_period_label(
        candidate.form, candidate.period_of_report, infer_fiscal_year_end_month(run.candidates)
    )
    if label in analysis.period_ends:
        return None  # that column is known to hold another period
    return label if label in _statement_periods(analysis.statements, candidate.base_form) else None


_ROLE_NAMES = {"prior_sequential": "preceding", "prior_year": "prior-year"}


def check_label_consistency(
    current: FilingCandidate,
    label: str | None,
    comparables: Sequence[tuple[str, FilingCandidate, str | None]],
) -> tuple[str | None, list[AnalysisWarning]]:
    """Guard: a comparable filing's column must be older than the analyzed filing's.

    ``comparables`` are ``(role, candidate, label)``. When one maps to the same or a later
    column, the analyzed filing's label is not trusted (returned as ``None``) and a
    ``fiscal_period_label_inconsistent`` warning names both filings.
    """
    current_index = _grid_index(label) if label else None
    if current_index is None:
        return label, []
    for role, candidate, other in comparables:
        other_index = _grid_index(other) if other else None
        if other_index is None or other_index < current_index:
            continue
        relation = "the same column as" if other == label else "a later column than"
        return None, [
            _warning(
                "fiscal_period_label_inconsistent",
                f"The {_ROLE_NAMES.get(role, role)} {candidate.form} {candidate.accession_number}"
                f"{_period_ended(candidate)} maps to statement column {other}, {relation} the "
                f"analyzed {current.form} {current.accession_number} ({label}"
                f"{_period_ended(current, comma=True)}); the analyzed filing's fiscal period is "
                "treated as unverified. " + _REFETCH_NOTE,
            )
        ]
    return label, []


def _period_ended(candidate: FilingCandidate, *, comma: bool = False) -> str:
    if candidate.period_of_report is None:
        return ""
    text = f"period ended {candidate.period_of_report}"
    return f", {text}" if comma else f" ({text})"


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
    extracted: tuple[FilingSections, list[AnalysisWarning], bool] | None = None,
) -> FilingSections:
    """Sections for one 10-Q/10-K: from cache when complete, else extracted and cached.

    ``analysis`` (current filing only) is (re)written into the accession's cache file.
    ``extracted`` is an :func:`extract_filing_sections` result already obtained this run
    (it is used instead of downloading the filing again).
    """
    if entry is None and extracted is None:
        entry = run.cache.load(candidate.accession_number, "filing_sections")
    if entry is not None and entry.sections_complete and entry.filing_sections is not None:
        sections = _with_label(entry.filing_sections, label)
        run.warnings.extend(entry.warnings)
        needs_write = analysis is not None and entry.analysis != analysis
        if needs_write:
            run.cache.save(
                entry.model_copy(update={"analysis": analysis, "filing_sections": sections})
            )
        return sections

    run.all_from_cache = False
    ref = run.ref(candidate, label)
    if extracted is not None:
        sections, warnings, complete = extracted
        sections = _with_label(sections, label)
    elif candidate.handle is None:
        sections, warnings, complete = (
            FilingSections(filing=ref),
            [
                _warning(
                    "filing_unavailable",
                    f"{candidate.form} {candidate.accession_number}: the filing could not be "
                    "retrieved from SEC EDGAR, so its narrative sections are missing.",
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
            )
        )
    return sections


#: ``build_earnings_release`` codes for a failed download (network, throttling): the text
#: built on such a run is a stand-in (the 8-K body) and must not be cached, so the next run
#: retries the press-release exhibit.
TRANSIENT_RELEASE_CODES = frozenset(
    {"earnings_release_attachments_failed", "earnings_release_exhibit_failed"}
)


def _is_provisional_release(warnings: Iterable[AnalysisWarning]) -> bool:
    return any(w.code in TRANSIENT_RELEASE_CODES for w in warnings)


def _earnings_release(run: _Run, accession_number: str) -> EarningsRelease | None:
    """The earnings release from cache, else built from the 8-K and cached.

    A release built after a failed exhibit download (the 8-K body stands in for the press
    release) is used for this run only and never cached; such entries written by older
    versions are ignored, so the exhibit is retried. An 8-K that simply has no EX-99
    exhibit is cached with its body text.
    """
    entry = run.cache.load(accession_number, "earnings_release")
    if (
        entry is not None
        and entry.earnings_release is not None
        and not _is_provisional_release(entry.warnings)
    ):
        run.warnings.extend(entry.warnings)
        return entry.earnings_release
    run.all_from_cache = False
    candidate = run.find(accession_number)
    if candidate is None or candidate.handle is None:
        run.warnings.append(
            _warning(
                "earnings_release_unavailable",
                f"8-K {accession_number}: the filing could not be retrieved from SEC EDGAR, "
                "so no earnings-release text is available. The next run tries again.",
            )
        )
        return None
    release, warnings = build_earnings_release(
        candidate.handle, run.ref(candidate), candidate.items
    )
    run.warnings.extend(warnings)
    if release is not None and not _is_provisional_release(warnings):
        run.cache.save(
            CacheEntry(
                accession_number=accession_number,
                kind="earnings_release",
                cached_at=datetime.now(UTC),
                earnings_release=release,
                warnings=warnings,
            )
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


def statement_period_counts(
    candidates: Iterable[FilingCandidate],
    current: FilingCandidate,
    *,
    quarters: int,
    years: int,
) -> tuple[int, int]:
    """Quarters and fiscal years to request from edgartools for ``current``.

    The standardized frames start at the newest reported period, so when the analyzed filing
    is not the newest periodic report, one more quarter is requested per newer 10-Q/10-K
    period and one more year per newer 10-K, bounded by ``MAX_STATEMENT_QUARTERS`` /
    ``MAX_STATEMENT_YEARS`` (never below the requested counts).
    """
    if current.period_of_report is None:
        return quarters, years
    newer = {
        (c.base_form, c.period_of_report)
        for c in candidates
        if c.base_form in ("10-Q", "10-K")
        and c.period_of_report is not None
        and c.period_of_report > current.period_of_report
    }
    newer_quarters = len({period for _, period in newer})
    newer_years = len({period for base, period in newer if base == "10-K"})
    return (
        min(quarters + newer_quarters, max(quarters, MAX_STATEMENT_QUARTERS)),
        min(years + newer_years, max(years, MAX_STATEMENT_YEARS)),
    )


def _build_analysis(
    run: _Run, current: FilingCandidate, *, quarters: int, years: int
) -> CachedAnalysis:
    """Fetch the statements, reconcile them with the reported XBRL facts and select the
    comparable filings and the earnings release (the cacheable analysis snapshot)."""
    warnings: list[AnalysisWarning] = []
    if current.is_amendment:
        warnings.append(
            _warning(
                "current_filing_is_amendment",
                f"The analyzed filing is an amendment ({current.form} filed "
                f"{current.filing_date}); it may restate or only partially repeat the "
                "original report.",
                "info",
            )
        )
    fetch_quarters, fetch_years = statement_period_counts(
        run.candidates, current, quarters=quarters, years=years
    )
    statements, statement_warnings = fetch_financial_statements(
        run.company, quarters=fetch_quarters, years=fetch_years, check_sums=False
    )
    warnings.extend(statement_warnings)
    labels = _analyzed_filing_labels(run, current)
    resolution = reconcile_statements(
        statements,
        form=current.form,
        period_of_report=current.period_of_report,
        dei_label=labels.dei_label,
        date_label=labels.date_label,
        pool=FactPool([*company_fact_records(run.company), *labels.records]),
        accession=current.accession_number,
        as_of=current.filing_date,
        quarters=quarters,
        years=years,
    )
    warnings.extend(resolution.warnings)
    prior_seq, prior_yr, comparable_warnings = _select_comparables(run, current)
    warnings.extend(comparable_warnings)
    release_candidate = select_earnings_release(
        run.candidates, current, include_amendments=run.include_amendments
    )
    if release_candidate is None:
        start, end = earnings_release_window(
            current, original=original_filing(run.candidates, current)
        )
        warnings.append(
            _warning(
                "earnings_release_not_found",
                f"No 8-K with Item 2.02 (results of operations) filed between {start} and "
                f"{end} for {run.ticker}; no earnings-release text is available.",
            )
        )
    return CachedAnalysis(
        include_amendments=run.include_amendments,
        quarters=quarters,
        years=years,
        statements=resolution.statements,
        fiscal_period_label=resolution.label,
        period_ends=resolution.period_ends,
        provisional=resolution.provisional,
        statements_version=STATEMENTS_VERSION,
        prior_sequential_accession=prior_seq.accession_number if prior_seq else None,
        prior_year_accession=prior_yr.accession_number if prior_yr else None,
        earnings_release_accession=(
            release_candidate.accession_number if release_candidate else None
        ),
        warnings=warnings,
        fetched_at=datetime.now(UTC),
    )


def _snapshot_quality(analysis: CachedAnalysis) -> tuple[bool, int]:
    """Orders snapshots: a verified current column first, then fewer missing tables."""
    missing = sum(getattr(analysis.statements, attr) is None for attr, *_ in _STATEMENT_SPECS)
    return analysis.fiscal_period_label is not None, -missing


def _comparable_candidate(
    run: _Run, accession_number: str | None, role: str
) -> FilingCandidate | None:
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
    return candidate


#: Forms a foreign private issuer files instead of 10-K/10-Q.
FOREIGN_ISSUER_FORMS = ("20-F", "40-F", "6-K")


def _foreign_issuer_forms(company: Any) -> list[str]:
    """Foreign-private-issuer forms in the company's (already loaded) filing list."""
    try:
        filings = company.get_filings(
            form=list(FOREIGN_ISSUER_FORMS), amendments=False, trigger_full_load=False
        )
        found = {c.base_form for c in candidates_from_filings(filings)}
    except Exception as exc:
        logger.info("Foreign-issuer form lookup failed: %s", exc)
        return []
    return [f for f in FOREIGN_ISSUER_FORMS if f in found]


def _no_filing_error(run: _Run, form: FormChoice) -> FetchError:
    """Why there is nothing to analyze, naming foreign private issuers explicitly."""
    wanted = "10-Q or 10-K" if form == "auto" else form
    name = f"{run.ticker} ({run.company_name})"
    foreign = _foreign_issuer_forms(run.company)
    periodic = sorted({c.base_form for c in run.candidates if c.base_form in PERIODIC_FORMS})
    if foreign and not periodic:
        return FetchError(
            f"{name} is a foreign private issuer: it files {', '.join(foreign)} reports "
            "instead of 10-Q/10-K reports. Only companies that file 10-Q/10-K reports are "
            "supported."
        )
    message = f"No {wanted} filing on SEC EDGAR for {name}."
    if foreign:
        message += (
            f" As a foreign private issuer it files {', '.join(foreign)} reports; only its "
            f"{' and '.join(periodic)} filings can be analyzed (use --form {periodic[0]})."
        )
    return FetchError(message)


def _resolve_amendment(
    run: _Run, amendment: FilingCandidate
) -> tuple[
    FilingCandidate,
    CacheEntry | None,
    tuple[FilingSections, list[AnalysisWarning], bool] | None,
]:
    """Keep an amended filing as the analyzed one only if it carries narrative sections.

    An amendment with no Risk Factors / MD&A text (e.g. a Part III-only 10-K/A) is replaced
    by its original when that is on file; one that repeats only some sections is kept. Both
    cases add an ``amendment_partial`` warning. Returns ``(analyzed filing, its cache entry,
    sections extracted this run)`` so the sections are not downloaded twice.
    """
    entry = run.cache.load(amendment.accession_number, "filing_sections")
    extracted: tuple[FilingSections, list[AnalysisWarning], bool] | None = None
    if entry is not None and entry.sections_complete and entry.filing_sections is not None:
        sections = entry.filing_sections.sections
    elif amendment.handle is None:
        return amendment, entry, None
    else:
        run.all_from_cache = False
        extracted = extract_filing_sections(amendment.handle, run.ref(amendment))
        if not extracted[2]:
            return amendment, entry, extracted  # failed: reported (and retried) as usual
        sections = extracted[0].sections
    present = [name for name in CANONICAL_SECTIONS if name in sections]
    if len(present) == len(CANONICAL_SECTIONS):
        return amendment, entry, extracted
    described = f"The {amendment.form} filed {amendment.filing_date}{_period_ended(amendment)}"
    original = original_filing(run.candidates, amendment)
    if not present and original is not None:
        if extracted is not None:  # the next run decides without downloading it again
            run.cache.save(
                CacheEntry(
                    accession_number=amendment.accession_number,
                    kind="filing_sections",
                    cached_at=datetime.now(UTC),
                    filing_sections=extracted[0],
                    warnings=extracted[1],
                    analysis=entry.analysis if entry is not None else None,
                )
            )
        run.warnings.append(
            _warning(
                "amendment_partial",
                f"{described} contains no Risk Factors or MD&A text that could be extracted "
                f"(for example a Part III-only amendment), so the original {original.form} "
                f"filed {original.filing_date} is analyzed instead.",
            )
        )
        return original, None, None
    missing = [name for name in CANONICAL_SECTIONS if name not in present]
    if present:
        scope = f"the narrative diff covers {' and '.join(present)} only"
    else:
        scope = "the original is not on file, so the narrative diff is empty"
    run.warnings.append(
        _warning(
            "amendment_partial",
            f"{described} has no {' or '.join(missing)} text that could be extracted "
            f"(amendments often repeat only part of the original report); {scope}.",
        )
    )
    return amendment, entry, extracted


def annual_report_between(
    candidates: Iterable[FilingCandidate],
    current: FilingCandidate,
    prior: FilingCandidate | None,
) -> FilingCandidate | None:
    """The 10-K whose period ends strictly between a 10-Q and its sequential comparator
    (a fiscal-Q1 10-Q is compared with the Q3 10-Q, skipping the annual report)."""
    if (
        current.base_form != "10-Q"
        or prior is None
        or current.period_of_report is None
        or prior.period_of_report is None
    ):
        return None
    low, high = prior.period_of_report, current.period_of_report
    between = [
        c
        for c in candidates
        if c.base_form == "10-K"
        and c.period_of_report is not None
        and low < c.period_of_report < high
    ]
    return max(
        between, key=lambda c: (c.period_of_report, not c.is_amendment, c.filing_date), default=None
    )


def _spans_annual_warning(
    prior: FilingCandidate, prior_label: str | None, annual: FilingCandidate
) -> AnalysisWarning:
    assert prior.period_of_report is not None and annual.period_of_report is not None
    which = ", ".join(x for x in (prior_label, f"period ended {prior.period_of_report}") if x)
    return _warning(
        "sequential_spans_annual_report",
        f"The sequential narrative diff compares against the preceding 10-Q ({which}), two "
        f"quarters back: the annual report ({annual.form}, period ended "
        f"{annual.period_of_report}) filed in between is not diffed, so paragraphs shown as "
        "removed may have moved to or been updated in that report rather than been dropped.",
        "info",
    )


def _file_modified(path: str) -> date | None:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).date()
    except (OSError, ValueError, OverflowError):
        return None


def _transcript_warnings(
    run: _Run,
    transcript: Transcript | None,
    current: FilingCandidate,
    label: str | None,
    transcripts_dir: Path,
) -> list[AnalysisWarning]:
    """Missing / unusable / possibly stale / truncated transcript notes for this run."""
    folder = Path(transcripts_dir) / run.ticker

    def listed(skipped: Sequence[tuple[Path, str]]) -> str:
        names = "; ".join(f"{path.name} ({problem})" for path, problem in skipped[:3])
        return names + (f"; +{len(skipped) - 3} more" if len(skipped) > 3 else "")

    if transcript is None:
        skipped = skipped_transcripts(Path(transcripts_dir), run.ticker)
        if skipped:
            return [
                _warning(
                    "transcript_unusable",
                    f"No usable earnings-call transcript in {folder}/: skipped "
                    f"{listed(skipped)}. Save the transcript as plain text (.txt or .md); "
                    "until then management commentary comes from the 8-K release only.",
                )
            ]
        return [
            _warning(
                "transcript_not_found",
                f"No earnings-call transcript in {folder}/ (.txt/.md); management commentary "
                "comes from the 8-K release only.",
                "info",
            )
        ]
    warnings: list[AnalysisWarning] = []
    if transcript.source == "auto_discovered":
        newer: list[tuple[Path, str]] = []
        for path in _transcript_files(Path(transcripts_dir), run.ticker):
            if str(path) == transcript.path:
                break
            _text, problem = _read_transcript(path)
            if problem is not None:
                newer.append((path, problem))
        if newer:
            warnings.append(
                _warning(
                    "transcript_unusable",
                    f"Skipped newer transcript files in {folder}/ that are not usable: "
                    f"{listed(newer)}; the older {Path(transcript.path).name} is used instead. "
                    "Save the transcript as plain text (.txt or .md).",
                )
            )
        fiscal_label = label or derive_fiscal_period_label(
            current.form, current.period_of_report, infer_fiscal_year_end_month(run.candidates)
        )
        reasons = transcript_staleness(
            transcript.path,
            modified=_file_modified(transcript.path),
            period_of_report=current.period_of_report,
            fiscal_label=fiscal_label,
            filing_date=current.filing_date,
        )
        if reasons:
            analyzed = " ".join(x for x in (fiscal_label, current.form) if x)
            warnings.append(
                _warning(
                    "transcript_possibly_stale",
                    f"The auto-discovered transcript {transcript.path} may not be the call for "
                    f"the analyzed {analyzed}{_period_ended(current)}: {'; '.join(reasons)}. "
                    "Check it, or pass --transcript PATH to choose the right call.",
                )
            )
    if transcript.truncated:
        warnings.append(
            _warning(
                "transcript_truncated",
                f"Transcript {transcript.path} truncated to {TRANSCRIPT_MAX_CHARS:,} characters.",
            )
        )
    return warnings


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

    * ``form="auto"``: the 10-Q/10-K with the newest period of report (then the newest
      filing for it). Amendments excluded unless ``include_amendments``; an amendment with no
      Risk Factors / MD&A text (e.g. Part III only) is replaced by its original
      (``amendment_partial`` warning).
    * Prior comparables: 10-K -> previous 10-K (``prior_sequential``); 10-Q -> immediately
      preceding 10-Q (``prior_sequential``) and same fiscal quarter a year earlier (``prior_year``).
      A fiscal-Q1 10-Q's preceding 10-Q is the Q3 one (info ``sequential_spans_annual_report``).
    * Statements: ``quarters`` discrete quarters + ``years`` fiscal years of income, balance
      sheet and cash flow (edgartools company facts), stored as ``StatementTable`` and
      reconciled with the reported XBRL facts (:func:`reconcile_statements`): the current
      column is verified against the filing's own values, mislabelled tables are rebuilt,
      missing line items back-filled and per-share rows restated onto the latest basis.
      More periods are requested when the analyzed filing is not the newest.
    * A provisional snapshot (statements unavailable or the fiscal period unverified) is
      re-fetched on the next run; the cached narrative sections are reused.
    * Latest 8-K with Item 2.02 filed near the current period (for an amendment: near the
      original filing), with EX-99.1 text if present.
    * Transcript via ``load_transcript``; an auto-discovered one whose file name or
      modification date points at another quarter gets a ``transcript_possibly_stale``
      warning.
    * Cache: ``{cache_dir}/{fs_safe_component(TICKER)}/{accession_number}.json``;
      ``refresh=True`` bypasses reads.

    Non-fatal gaps become ``AnalysisWarning`` entries in ``FetchResult.warnings``. A malformed
    ticker or an unusable explicit transcript raises ``InputError`` before any SEC request;
    a company with no 10-Q/10-K (e.g. a 20-F/6-K foreign private issuer) raises
    ``FetchError``.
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
        cache=FilingCache(Path(cache_dir) / fs_safe_component(symbol), read_enabled=not refresh),
        include_amendments=include_amendments,
    )
    current = select_current_filing(run.candidates, form, include_amendments=include_amendments)
    if current is None:
        run.load_full_history()
        current = select_current_filing(run.candidates, form, include_amendments=include_amendments)
    if current is None:
        raise _no_filing_error(run, form)
    current_entry: CacheEntry | None = None
    current_extracted: tuple[FilingSections, list[AnalysisWarning], bool] | None = None
    if current.is_amendment:
        current, current_entry, current_extracted = _resolve_amendment(run, current)
    logger.info("Current filing for %s: %s %s", symbol, current.form, current.accession_number)

    if current_entry is None and current_extracted is None:
        current_entry = run.cache.load(current.accession_number, "filing_sections")
    cached = current_entry.analysis if current_entry is not None else None
    if cached is not None and (
        cached.include_amendments != include_amendments
        or cached.quarters != quarters
        or cached.years != years
    ):
        cached = None

    analysis = cached
    if cached is not None and (
        cached.provisional or cached.statements_version < STATEMENTS_VERSION
    ):
        # A provisional snapshot (statement fetch failed, fiscal period unverified) or one
        # built by older reconciliation code is rebuilt; cached sections are reused.
        analysis = None
    analysis_is_fresh = analysis is None
    if analysis is None:
        run.all_from_cache = False
        analysis = _build_analysis(run, current, quarters=quarters, years=years)
        if (
            cached is not None
            and cached.statements_version >= STATEMENTS_VERSION
            and _snapshot_quality(analysis) < _snapshot_quality(cached)
        ):
            # Never replace a provisional snapshot with a worse one (e.g. SEC throttling).
            analysis, analysis_is_fresh = cached, False
    run.warnings.extend(analysis.warnings)

    comparables: list[tuple[str, FilingCandidate, str | None]] = []
    for role, accession_number in (
        ("prior_sequential", analysis.prior_sequential_accession),
        ("prior_year", analysis.prior_year_accession),
    ):
        candidate = _comparable_candidate(run, accession_number, role)
        if candidate is not None:
            comparables.append((role, candidate, _prior_label(run, candidate, analysis)))
    current_label, guard_warnings = check_label_consistency(
        current, analysis.fiscal_period_label, comparables
    )
    run.warnings.extend(guard_warnings)
    if guard_warnings and not analysis.provisional:
        # The statement columns contradict the comparables: check them again next run.
        analysis = analysis.model_copy(update={"provisional": True})

    current_sections = _filing_sections(
        run,
        current,
        label=current_label,
        entry=current_entry,
        analysis=analysis,
        extracted=current_extracted,
    )
    sections = {
        role: _filing_sections(run, candidate, label=label)
        for role, candidate, label in comparables
    }
    prior_sequential = sections.get("prior_sequential")
    prior_year = sections.get("prior_year")
    release = (
        _earnings_release(run, analysis.earnings_release_accession)
        if analysis.earnings_release_accession
        else None
    )

    for role, candidate, label in comparables:
        annual = (
            annual_report_between(run.candidates, current, candidate)
            if role == "prior_sequential"
            else None
        )
        if annual is not None:
            run.warnings.append(_spans_annual_warning(candidate, label, annual))
    run.warnings.extend(
        _transcript_warnings(run, transcript, current, current_label, transcripts_dir)
    )
    cache_warning = run.cache.problems_warning()
    if cache_warning is not None:
        run.warnings.append(cache_warning)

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
