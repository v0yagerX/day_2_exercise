"""Deterministic Markdown memo + JSON bundle writer (Workstream D).

Renders ``{YYYY-MM-DD}_{FORM}_bundle.json`` and ``{YYYY-MM-DD}_{FORM}_memo.md`` under
``{out_dir}/{TICKER}/`` where the date is the current filing's ``filing_date``. The memo holds
exact quantitative tables, quality flags, clickable EDGAR links and one placeholder block per
``models.QUALITATIVE_SECTIONS`` entry (format defined in ``models``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from earnings_analyzer.models import AnalysisBundle, DeltaUnit, MetricUnit, ReportArtifacts

Align = Literal["left", "right", "center"]


def format_value(value: float | None, unit: MetricUnit) -> str:
    """Human formatting (``$13.38B``, ``53.9%``, ``1.66B shares``, ``2.72x``).

    Returns ``"n/a"`` for ``None``.
    """
    raise NotImplementedError


def format_delta(value: float | None, delta_unit: DeltaUnit) -> str:
    """Signed delta (``+16.0%``, ``-120 bps``, ``+0.15``); ``"n/a"`` for None."""
    raise NotImplementedError


def render_markdown_table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], align: Sequence[Align] | None = None
) -> str:
    """GitHub-flavored Markdown table; escapes ``|`` and newlines inside cells."""
    raise NotImplementedError


def render_memo(bundle: AnalysisBundle) -> str:
    """The full Markdown research memo for ``bundle``."""
    raise NotImplementedError


def bundle_to_json(bundle: AnalysisBundle) -> str:
    """Pretty JSON for the bundle (no NaN/Infinity tokens)."""
    raise NotImplementedError


def artifact_stem(bundle: AnalysisBundle) -> str:
    """``{filing_date:%Y-%m-%d}_{form}``, e.g. ``2026-11-04_10-Q`` (``/`` in form -> ``-``)."""
    raise NotImplementedError


def write_artifacts(bundle: AnalysisBundle, out_dir: Path = Path("reports")) -> ReportArtifacts:
    """Write bundle JSON + memo Markdown under ``out_dir/{TICKER}/`` and return their paths."""
    raise NotImplementedError


def find_unfilled_placeholders(memo_text: str) -> list[str]:
    """Section ids whose ``CLAUDE_QUALITATIVE_SECTION`` block is still present in ``memo_text``."""
    raise NotImplementedError
