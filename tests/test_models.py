"""Contract tests for the shared Pydantic models (the frozen inter-module interface)."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from earnings_analyzer.models import (
    METRIC_CATALOG,
    METRIC_SPECS,
    QUALITATIVE_CLOSE_MARKER,
    QUALITATIVE_SECTIONS,
    FilingRef,
    MetricValue,
    ParagraphDiff,
    PeriodTable,
    PeriodTableRow,
    StatementTable,
    coerce_finite,
    is_period_label,
    period_columns,
    prior_quarter_label,
    qualitative_open_marker,
    year_ago_label,
)
from tests.conftest import make_filing_ref


def test_period_label_arithmetic():
    assert prior_quarter_label("Q1 2026") == "Q4 2025"
    assert prior_quarter_label("Q3 2026") == "Q2 2026"
    assert prior_quarter_label("FY 2025") is None
    assert year_ago_label("Q3 2026") == "Q3 2025"
    assert year_ago_label("FY 2025") == "FY 2024"
    assert year_ago_label("label") is None
    assert is_period_label("Q4 2024") and not is_period_label("Q5 2024")


@pytest.mark.parametrize("raw", [float("nan"), float("inf"), None, pd.NA, "nan", ""])
def test_coerce_finite_maps_missing_to_none(raw):
    assert coerce_finite(raw) is None


def test_metric_value_never_stores_nan_and_serializes_null():
    mv = MetricValue(
        key="revenue",
        name="Revenue",
        current=float("nan"),
        prior_yoy=10.0,
        unit="USD",
        delta_unit="pct",
    )
    assert mv.current is None
    payload = json.loads(mv.model_dump_json())
    assert payload["current"] is None
    assert "NaN" not in mv.model_dump_json()


def test_filing_ref_validation_and_url():
    ref = make_filing_ref(ticker=" amd ")
    assert ref.ticker == "AMD"
    assert ref.sec_url == (
        "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000191/"
        "0001234567-26-000191-index.html"
    )
    with pytest.raises(ValidationError):
        make_filing_ref(accession_number="bad")
    with pytest.raises(ValidationError):
        FilingRef(**{**ref.model_dump(), "sec_url": "http://example.com/x"})


def test_paragraph_diff_shape_rules():
    ParagraphDiff(section_name="MD&A", change_type="added", similarity_score=0.0, new_text="x")
    ParagraphDiff(section_name="MD&A", change_type="removed", similarity_score=0.0, old_text="x")
    ParagraphDiff(
        section_name="MD&A",
        change_type="modified",
        similarity_score=0.6,
        old_text="a",
        new_text="b",
    )
    with pytest.raises(ValidationError):
        ParagraphDiff(section_name="MD&A", change_type="added", similarity_score=0.0, old_text="x")
    with pytest.raises(ValidationError):
        ParagraphDiff(
            section_name="MD&A", change_type="modified", similarity_score=0.5, new_text="b"
        )


def test_statement_table_round_trip_preserves_missing():
    df = pd.DataFrame(
        {
            "label": ["Total Revenue", "Gross Profit"],
            "depth": [0, 0],
            "Q3 2026": [100.0, float("nan")],
            "Q2 2026": [90.0, 40.0],
        },
        index=pd.Index(["Revenues", "GrossProfit"], name="concept"),
    )
    table = StatementTable.from_dataframe(df, statement="income", frequency="quarterly")
    assert table.periods == ["Q3 2026", "Q2 2026"]
    assert table.rows[1].values["Q3 2026"] is None
    back = table.to_dataframe()
    assert period_columns(back) == ["Q3 2026", "Q2 2026"]
    assert math.isnan(back.loc["GrossProfit", "Q3 2026"])
    assert back.loc["Revenues", "Q2 2026"] == 90.0
    assert json.loads(table.model_dump_json())["rows"][1]["values"]["Q3 2026"] is None


def test_period_table_alignment_enforced():
    with pytest.raises(ValidationError):
        PeriodTable(
            periods=["Q3 2026", "Q2 2026"],
            rows=[PeriodTableRow(key="revenue", name="Revenue", unit="USD", values=[1.0])],
        )


def test_catalog_and_markers_are_consistent():
    assert len(METRIC_SPECS) == len(METRIC_CATALOG)
    for spec in METRIC_CATALOG:
        assert (spec.unit == "%") == (spec.delta_unit == "bps"), spec
    ids = [sid for sid, _ in QUALITATIVE_SECTIONS]
    assert len(ids) == len(set(ids)) == 6
    assert qualitative_open_marker("executive_verdict") == (
        '<!-- CLAUDE_QUALITATIVE_SECTION id="executive_verdict" -->'
    )
    assert QUALITATIVE_CLOSE_MARKER == "<!-- /CLAUDE_QUALITATIVE_SECTION -->"
    assert datetime.now(UTC).tzinfo is not None


def test_fs_safe_component_prefixes_windows_reserved_names():
    from earnings_analyzer.models import fs_safe_component

    assert fs_safe_component("CON") == "_CON"
    assert fs_safe_component("con.a") == "_con.a"
    assert fs_safe_component("LPT1") == "_LPT1"
    assert fs_safe_component("AMD") == "AMD"
    assert fs_safe_component("BRK-B") == "BRK-B"
    assert fs_safe_component("CONE") == "CONE"
