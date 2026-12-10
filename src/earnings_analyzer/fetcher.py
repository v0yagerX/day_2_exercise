"""SEC EDGAR ingestion and local caching (Workstream A).

Public API (signatures are locked; other modules depend on them):

* ``configure_identity`` — read ``EDGAR_IDENTITY`` and call ``edgar.set_identity``.
* ``fetch_analysis_inputs`` — everything one analysis run needs, as a ``FetchResult``.
* ``load_transcript`` — optional local earnings-call transcript.

Narrative sections are extracted with ``diff_engine.extract_sections(report, form)`` where
``report`` is the edgartools ``TenQ``/``TenK`` object (``filing.obj()``); the fetcher caches
the returned raw section text inside ``FilingSections``.
"""

from __future__ import annotations

from pathlib import Path

from earnings_analyzer.models import FetchResult, FormChoice, Transcript

DEFAULT_CACHE_DIR = Path("data/cache")
DEFAULT_TRANSCRIPTS_DIR = Path("data/transcripts")
EDGAR_IDENTITY_ENV = "EDGAR_IDENTITY"


class EdgarIdentityError(RuntimeError):
    """``EDGAR_IDENTITY`` is missing or malformed; the message tells the user how to fix it."""


class FetchError(RuntimeError):
    """A fatal, user-actionable fetch problem (unknown ticker, no 10-Q/10-K on file, ...)."""


def configure_identity(identity: str | None = None) -> str:
    """Resolve the SEC identity (argument, else ``$EDGAR_IDENTITY``) and register it.

    Raises ``EdgarIdentityError`` with an actionable message when unset/blank or when it does
    not contain an email address. Returns the identity string that was set.
    """
    raise NotImplementedError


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
    """
    raise NotImplementedError


def load_transcript(
    ticker: str,
    *,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    explicit_path: Path | None = None,
) -> Transcript | None:
    """Explicit path wins (error if missing); else newest ``.txt``/``.md`` in
    ``{transcripts_dir}/{TICKER}/`` by modification time; ``None`` if there is none."""
    raise NotImplementedError
