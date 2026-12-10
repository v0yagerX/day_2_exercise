"""Glue: ``FetchResult`` -> metrics -> diff_engine -> ``AnalysisBundle`` (Workstream D)."""

from __future__ import annotations

from datetime import datetime

from earnings_analyzer.diff_engine import DEFAULT_MAX_DIFFS, Radar
from earnings_analyzer.models import AnalysisBundle, FetchResult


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
    raise NotImplementedError
