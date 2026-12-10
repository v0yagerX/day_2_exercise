"""Glue: ``FetchResult`` -> metrics -> diff_engine -> ``AnalysisBundle`` (Workstream D).

No I/O and no math of its own: the numbers come from ``metrics`` and the narrative diffs from
``diff_engine``. The modules are referenced as ``metrics.summarize_statements`` /
``diff_engine.build_filing_diff`` (not imported by name) so tests can monkeypatch them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime

import earnings_analyzer
from earnings_analyzer import diff_engine, metrics
from earnings_analyzer.diff_engine import DEFAULT_MAX_DIFFS, Radar
from earnings_analyzer.models import (
    DEFAULT_RADAR_TOPICS,
    AnalysisBundle,
    AnalysisWarning,
    BundleMetadata,
    FetchResult,
    FilingDiffResult,
    PeriodBasis,
)

logger = logging.getLogger(__name__)

#: Fetcher warning codes that already explain a missing or untrusted fiscal-period label; when
#: one is present the pipeline does not add its own ``fiscal_period_label_missing``.
FISCAL_LABEL_EXPLAINED_CODES = frozenset(
    {
        "fiscal_period_label_unverified",
        "fiscal_period_label_conflict",
        "fiscal_period_label_inconsistent",
        "statement_columns_stale",
    }
)


def period_basis_for_form(form: str) -> PeriodBasis:
    """``"annual"`` for 10-K / 10-K/A (and other ``10-K*`` forms), else ``"quarterly"``."""
    return "annual" if form.strip().upper().startswith("10-K") else "quarterly"


def merge_warnings(*groups: Iterable[AnalysisWarning]) -> list[AnalysisWarning]:
    """Concatenate warning lists, dropping repeats of ``(source, code, message)``; first
    occurrence wins and order is preserved."""
    seen: set[tuple[str, str, str]] = set()
    merged: list[AnalysisWarning] = []
    for group in groups:
        for warning in group:
            key = (warning.source, warning.code, warning.message)
            if key not in seen:
                seen.add(key)
                merged.append(warning)
    return merged


def _pipeline_warning(code: str, message: str) -> AnalysisWarning:
    logger.info("%s: %s", code, message)
    return AnalysisWarning(source="pipeline", code=code, message=message)


def assemble_bundle(
    fetch: FetchResult,
    *,
    max_diffs: int = DEFAULT_MAX_DIFFS,
    radar: Radar | None = None,
    generated_at: datetime | None = None,
) -> AnalysisBundle:
    """Run metrics (quarterly basis for 10-Q, annual for 10-K) and the narrative diffs
    (primary = ``prior_sequential``; ``filing_diff_yoy`` from ``prior_year`` for 10-Qs), attach
    the 8-K release and transcript text to the primary diff, and merge all warnings."""
    if max_diffs < 0:
        raise ValueError(f"max_diffs must be >= 0, got {max_diffs}")
    own: list[AnalysisWarning] = []
    current_ref = fetch.current.filing
    form = current_ref.form
    if fetch.form != form:
        own.append(
            _pipeline_warning(
                "form_mismatch",
                f"The fetched form {fetch.form} differs from the current filing's form {form}; "
                "the filing's form is used.",
            )
        )
    basis = period_basis_for_form(form)
    current_period = current_ref.fiscal_period_label

    financials = metrics.summarize_statements(
        fetch.statements, period_basis=basis, current_period=current_period
    )
    explained = any(w.code in FISCAL_LABEL_EXPLAINED_CODES for w in fetch.warnings)
    if current_period is None and not explained:
        used = financials.current_period
        own.append(
            _pipeline_warning(
                "fiscal_period_label_missing",
                f"The current {form} has no fiscal-period label; "
                + (
                    f"metrics use the newest statement period available ({used}), which may "
                    "be an earlier period than the filing."
                    if used
                    else "no statement period could be matched, so current-period metrics are n/a."
                ),
            )
        )

    release_text = fetch.earnings_release.text if fetch.earnings_release is not None else None
    transcript_text = fetch.transcript.text if fetch.transcript is not None else None
    filing_diff = diff_engine.build_filing_diff(
        fetch.current,
        fetch.prior_sequential,
        comparison="sequential",
        radar=radar,
        max_diffs=max_diffs,
        earnings_release_text=release_text,
        transcript_text=transcript_text,
    )

    filing_diff_yoy: FilingDiffResult | None = None
    if basis == "quarterly" and fetch.prior_year is not None:
        filing_diff_yoy = diff_engine.build_filing_diff(
            fetch.current,
            fetch.prior_year,
            comparison="year_over_year",
            radar=radar,
            max_diffs=max_diffs,
        )
    elif basis == "annual" and fetch.prior_year is not None:
        logger.debug("Ignoring prior_year filing for a 10-K: the sequential diff is already YoY")

    metadata = BundleMetadata(
        tool_version=earnings_analyzer.__version__,
        generated_at=generated_at if generated_at is not None else datetime.now(UTC),
        ticker=fetch.ticker,
        cik=fetch.cik,
        company_name=fetch.company_name,
        form=form,
        period_basis=basis,
        current_filing=current_ref,
        prior_sequential_filing=(
            fetch.prior_sequential.filing if fetch.prior_sequential is not None else None
        ),
        prior_year_filing=(
            fetch.prior_year.filing
            if basis == "quarterly" and fetch.prior_year is not None
            else None
        ),
        earnings_release_filing=(
            fetch.earnings_release.filing if fetch.earnings_release is not None else None
        ),
        transcript_path=fetch.transcript.path if fetch.transcript is not None else None,
        earnings_release_exhibit=(
            fetch.earnings_release.exhibit if fetch.earnings_release is not None else None
        ),
        earnings_release_truncated=(
            fetch.earnings_release.truncated if fetch.earnings_release is not None else False
        ),
        transcript_truncated=fetch.transcript.truncated if fetch.transcript is not None else False,
        radar_topics=list(radar) if radar is not None else list(DEFAULT_RADAR_TOPICS),
        max_diffs=max_diffs,
    )
    warnings = merge_warnings(
        fetch.warnings,
        financials.warnings,
        filing_diff.warnings,
        filing_diff_yoy.warnings if filing_diff_yoy is not None else (),
        own,
    )
    return AnalysisBundle(
        metadata=metadata,
        financials=financials,
        filing_diff=filing_diff,
        filing_diff_yoy=filing_diff_yoy,
        warnings=warnings,
    )
