"""Workstream D: ``pipeline.assemble_bundle`` wiring with faked metrics / diff_engine."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest

import earnings_analyzer
from earnings_analyzer import diff_engine, metrics, pipeline, report_scaffold
from earnings_analyzer.models import (
    DEFAULT_RADAR_TOPICS,
    AnalysisBundle,
    AnalysisWarning,
    FetchResult,
    FilingDiffResult,
    FilingSections,
    FinancialStatements,
    FinancialSummary,
)
from tests.bundle_factory import (
    CURRENT_10K,
    CURRENT_10Q,
    FETCHER_WARNING,
    PRIOR_10K,
    PRIOR_10Q,
    PRIOR_YEAR_10Q,
    RELEASE_8K_K,
    RELEASE_8K_Q,
    TRANSCRIPT_PATH,
    make_fetch_result,
    make_financials,
)

FIXED_TIME = datetime(2026, 11, 5, 14, 3, 7, tzinfo=UTC)


class Recorder:
    """Fakes for ``metrics.summarize_statements`` and ``diff_engine.build_filing_diff``."""

    def __init__(
        self,
        *,
        metric_warnings: list[AnalysisWarning] | None = None,
        diff_warnings: dict[str, list[AnalysisWarning]] | None = None,
    ) -> None:
        self.metric_calls: list[dict[str, Any]] = []
        self.diff_calls: list[dict[str, Any]] = []
        self.metric_warnings = metric_warnings or []
        self.diff_warnings = diff_warnings or {}

    def summarize_statements(
        self,
        statements: FinancialStatements,
        *,
        period_basis: str = "quarterly",
        current_period: str | None = None,
    ) -> FinancialSummary:
        self.metric_calls.append(
            {"statements": statements, "period_basis": period_basis, "current": current_period}
        )
        summary = make_financials("10-K" if period_basis == "annual" else "10-Q")
        return summary.model_copy(update={"warnings": list(self.metric_warnings)})

    def build_filing_diff(
        self,
        current: FilingSections,
        prior: FilingSections | None,
        *,
        comparison: str = "sequential",
        radar: Any = None,
        max_diffs: int = 40,
        earnings_release_text: str | None = None,
        transcript_text: str | None = None,
    ) -> FilingDiffResult:
        self.diff_calls.append(
            {
                "current": current,
                "prior": prior,
                "comparison": comparison,
                "radar": radar,
                "max_diffs": max_diffs,
                "release": earnings_release_text,
                "transcript": transcript_text,
            }
        )
        return FilingDiffResult(
            comparison=comparison,  # type: ignore[arg-type]
            current_filing=current.filing,
            prior_filing=prior.filing if prior is not None else None,
            earnings_release_8k_text=earnings_release_text,
            transcript_text=transcript_text,
            warnings=list(self.diff_warnings.get(comparison, [])),
        )


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(metrics, "summarize_statements", recorder.summarize_statements)
    monkeypatch.setattr(diff_engine, "build_filing_diff", recorder.build_filing_diff)
    return recorder


def test_10q_quarterly_basis_with_sequential_and_yoy_diffs(fake: Recorder) -> None:
    fetch = make_fetch_result("10-Q")
    bundle = pipeline.assemble_bundle(fetch, max_diffs=25, generated_at=FIXED_TIME)

    assert fake.metric_calls == [
        {"statements": fetch.statements, "period_basis": "quarterly", "current": "Q3 2026"}
    ]
    assert [c["comparison"] for c in fake.diff_calls] == ["sequential", "year_over_year"]
    sequential, yoy = fake.diff_calls
    assert sequential["current"] == fetch.current and sequential["prior"] == fetch.prior_sequential
    assert yoy["current"] == fetch.current and yoy["prior"] == fetch.prior_year
    assert {c["max_diffs"] for c in fake.diff_calls} == {25}

    assert bundle.metadata.period_basis == "quarterly"
    assert bundle.financials.period_basis == "quarterly"
    assert bundle.filing_diff.comparison == "sequential"
    assert bundle.filing_diff.prior_filing == PRIOR_10Q
    assert bundle.filing_diff_yoy is not None
    assert bundle.filing_diff_yoy.comparison == "year_over_year"
    assert bundle.filing_diff_yoy.prior_filing == PRIOR_YEAR_10Q


def test_8k_and_transcript_text_only_on_primary_diff(fake: Recorder) -> None:
    fetch = make_fetch_result("10-Q")
    assert fetch.earnings_release is not None and fetch.transcript is not None
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    sequential, yoy = fake.diff_calls
    assert sequential["release"] == fetch.earnings_release.text
    assert sequential["transcript"] == fetch.transcript.text
    assert yoy["release"] is None and yoy["transcript"] is None
    assert bundle.filing_diff.earnings_release_8k_text == fetch.earnings_release.text
    assert bundle.filing_diff.transcript_text == fetch.transcript.text
    assert bundle.filing_diff_yoy is not None
    assert bundle.filing_diff_yoy.earnings_release_8k_text is None
    assert bundle.filing_diff_yoy.transcript_text is None


def test_10k_annual_basis_without_yoy_diff(fake: Recorder) -> None:
    fetch = make_fetch_result("10-K")
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    assert fake.metric_calls[0]["period_basis"] == "annual"
    assert fake.metric_calls[0]["current"] == "FY 2025"
    assert [c["comparison"] for c in fake.diff_calls] == ["sequential"]
    assert fake.diff_calls[0]["prior"].filing == PRIOR_10K
    assert bundle.metadata.period_basis == "annual"
    assert bundle.metadata.form == "10-K"
    assert bundle.metadata.current_filing == CURRENT_10K
    assert bundle.metadata.prior_year_filing is None
    assert bundle.metadata.earnings_release_filing == RELEASE_8K_K
    assert bundle.filing_diff_yoy is None


def test_10k_amendment_is_annual(fake: Recorder) -> None:
    bundle = pipeline.assemble_bundle(make_fetch_result("10-K/A"), generated_at=FIXED_TIME)
    assert bundle.metadata.form == "10-K/A"
    assert bundle.metadata.period_basis == "annual"
    assert bundle.filing_diff_yoy is None


def test_10q_without_prior_year_or_extras(fake: Recorder) -> None:
    fetch = make_fetch_result(
        "10-Q", with_prior_year=False, with_release=False, with_transcript=False
    )
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    assert [c["comparison"] for c in fake.diff_calls] == ["sequential"]
    assert fake.diff_calls[0]["release"] is None and fake.diff_calls[0]["transcript"] is None
    assert bundle.filing_diff_yoy is None
    meta = bundle.metadata
    assert meta.prior_year_filing is None
    assert meta.earnings_release_filing is None
    assert meta.transcript_path is None


def test_missing_prior_sequential_is_passed_through(fake: Recorder) -> None:
    fetch = make_fetch_result("10-Q", with_prior_sequential=False)
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    assert fake.diff_calls[0]["prior"] is None
    assert bundle.metadata.prior_sequential_filing is None
    assert bundle.filing_diff.prior_filing is None


def test_metadata_fields(fake: Recorder) -> None:
    fetch = make_fetch_result("10-Q")
    bundle = pipeline.assemble_bundle(fetch, max_diffs=12, generated_at=FIXED_TIME)
    meta = bundle.metadata
    assert meta.tool_version == earnings_analyzer.__version__
    assert meta.generated_at == FIXED_TIME
    assert (meta.ticker, meta.cik, meta.company_name) == (
        fetch.ticker,
        fetch.cik,
        fetch.company_name,
    )
    assert meta.form == "10-Q"
    assert meta.current_filing == CURRENT_10Q
    assert meta.prior_sequential_filing == PRIOR_10Q
    assert meta.prior_year_filing == PRIOR_YEAR_10Q
    assert meta.earnings_release_filing == RELEASE_8K_Q
    assert meta.transcript_path == TRANSCRIPT_PATH
    assert meta.radar_topics == list(DEFAULT_RADAR_TOPICS)
    assert meta.max_diffs == 12


def test_generated_at_defaults_to_now_utc(fake: Recorder) -> None:
    before = datetime.now(UTC)
    bundle = pipeline.assemble_bundle(make_fetch_result())
    after = datetime.now(UTC)
    assert bundle.metadata.generated_at.tzinfo is not None
    assert before <= bundle.metadata.generated_at <= after


def test_custom_radar_is_forwarded_and_named(fake: Recorder) -> None:
    radar = {"export controls": [r"\bexport (?:controls?|licen[cs]es?)\b"], "GPU": [r"\bGPUs?\b"]}
    bundle = pipeline.assemble_bundle(make_fetch_result(), radar=radar, generated_at=FIXED_TIME)
    assert all(call["radar"] is radar for call in fake.diff_calls)
    assert bundle.metadata.radar_topics == ["export controls", "GPU"]


def test_warnings_merged_in_order_and_deduplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    w_metrics = AnalysisWarning(source="metrics", code="missing_line_item", message="No dividends.")
    w_seq = AnalysisWarning(source="diff_engine", code="section_missing", message="No MD&A.")
    w_yoy = AnalysisWarning(source="diff_engine", code="section_size_mismatch", message="10x.")
    recorder = Recorder(
        metric_warnings=[w_metrics, FETCHER_WARNING],  # duplicate of a fetch warning
        diff_warnings={
            "sequential": [w_seq],
            "year_over_year": [w_seq.model_copy(), w_yoy],  # duplicate across diffs
        },
    )
    monkeypatch.setattr(metrics, "summarize_statements", recorder.summarize_statements)
    monkeypatch.setattr(diff_engine, "build_filing_diff", recorder.build_filing_diff)
    fetch = make_fetch_result(warnings=[FETCHER_WARNING, FETCHER_WARNING.model_copy()])
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    assert bundle.warnings == [FETCHER_WARNING, w_metrics, w_seq, w_yoy]
    # component results keep their own warnings untouched
    assert bundle.financials.warnings == [w_metrics, FETCHER_WARNING]
    assert bundle.filing_diff_yoy is not None
    assert bundle.filing_diff_yoy.warnings == [w_seq, w_yoy]


def test_same_code_different_message_is_kept() -> None:
    a = AnalysisWarning(source="fetcher", code="cache_corrupt", message="file a")
    b = AnalysisWarning(source="fetcher", code="cache_corrupt", message="file b")
    c = AnalysisWarning(source="metrics", code="cache_corrupt", message="file a")
    assert pipeline.merge_warnings([a, b], [a, c], []) == [a, b, c]


def _unlabeled(fetch: FetchResult) -> FetchResult:
    current = fetch.current.model_copy(
        update={"filing": fetch.current.filing.model_copy(update={"fiscal_period_label": None})}
    )
    return fetch.model_copy(update={"current": current})


def test_missing_fiscal_label_records_pipeline_warning(fake: Recorder) -> None:
    fetch = _unlabeled(make_fetch_result(warnings=[]))  # nothing from the fetcher explains it
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    assert fake.metric_calls[0]["current"] is None
    own = [w for w in bundle.warnings if w.source == "pipeline"]
    assert [w.code for w in own] == ["fiscal_period_label_missing"]
    assert own[0].severity == "warning"
    assert own[0].message == (
        "The current 10-Q has no fiscal-period label; metrics use the newest statement period "
        "available (Q3 2026), which may be an earlier period than the filing."
    )


def test_missing_fiscal_label_message_when_metrics_have_no_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = Recorder()

    def no_period(statements: FinancialStatements, **kwargs: Any) -> FinancialSummary:
        summary = recorder.summarize_statements(statements, **kwargs)
        return summary.model_copy(update={"current_period": None})

    monkeypatch.setattr(metrics, "summarize_statements", no_period)
    monkeypatch.setattr(diff_engine, "build_filing_diff", recorder.build_filing_diff)
    bundle = pipeline.assemble_bundle(
        _unlabeled(make_fetch_result(warnings=[])), generated_at=FIXED_TIME
    )
    (own,) = [w for w in bundle.warnings if w.source == "pipeline"]
    assert own.message.endswith(
        "no statement period could be matched, so current-period metrics are n/a."
    )
    assert "None" not in own.message


@pytest.mark.parametrize(
    "code",
    [
        "fiscal_period_label_unverified",
        "fiscal_period_label_conflict",
        "fiscal_period_label_inconsistent",
        "statement_columns_stale",
    ],
)
def test_fetcher_explained_label_gets_no_duplicate_pipeline_warning(
    fake: Recorder, code: str
) -> None:
    explained = AnalysisWarning(
        source="fetcher",
        code=code,
        message="Could not match the current filing to a statement column.",
    )
    fetch = _unlabeled(make_fetch_result(warnings=[explained]))
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    fiscal = [w for w in bundle.warnings if "fiscal_period" in w.code or "stale" in w.code]
    assert fiscal == [explained]  # exactly one fiscal-label warning
    assert not [w for w in bundle.warnings if w.source == "pipeline"]


def test_form_mismatch_message_is_plain_english(fake: Recorder) -> None:
    fetch = make_fetch_result("10-Q").model_copy(update={"form": "10-Q/A"})
    bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    (own,) = [w for w in bundle.warnings if w.source == "pipeline"]
    assert own.code == "form_mismatch"
    assert own.message == (
        "The fetched form 10-Q/A differs from the current filing's form 10-Q; the filing's form "
        "is used."
    )


def test_metadata_records_release_exhibit_and_truncation(fake: Recorder) -> None:
    plain = pipeline.assemble_bundle(make_fetch_result(), generated_at=FIXED_TIME).metadata
    assert plain.earnings_release_exhibit == "EX-99.1"
    assert plain.earnings_release_truncated is False and plain.transcript_truncated is False
    clipped = pipeline.assemble_bundle(
        make_fetch_result(release_truncated=True, transcript_truncated=True),
        generated_at=FIXED_TIME,
    ).metadata
    assert clipped.earnings_release_truncated is True and clipped.transcript_truncated is True
    bare = pipeline.assemble_bundle(
        make_fetch_result(with_release=False, with_transcript=False), generated_at=FIXED_TIME
    ).metadata
    assert bare.earnings_release_exhibit is None
    assert bare.earnings_release_truncated is False and bare.transcript_truncated is False


def test_negative_max_diffs_rejected(fake: Recorder) -> None:
    with pytest.raises(ValueError):
        pipeline.assemble_bundle(make_fetch_result(), max_diffs=-1)


@pytest.mark.parametrize(
    ("form", "basis"),
    [("10-Q", "quarterly"), ("10-Q/A", "quarterly"), ("10-K", "annual"), ("10-K/A", "annual")],
)
def test_period_basis_for_form(form: str, basis: str) -> None:
    assert pipeline.period_basis_for_form(form) == basis


def test_end_to_end_with_real_metrics_and_diff_engine() -> None:
    """Smoke test against the real (parallel-developed) modules when they are implemented."""
    fetch: FetchResult = make_fetch_result("10-Q")
    try:
        bundle = pipeline.assemble_bundle(fetch, generated_at=FIXED_TIME)
    except NotImplementedError:
        pytest.skip("metrics / diff_engine not implemented yet")
    assert isinstance(bundle, AnalysisBundle)
    assert AnalysisBundle.model_validate_json(bundle.to_json()) == bundle
    assert bundle.financials.period_basis == "quarterly"
    assert bundle.filing_diff_yoy is not None
    assert bundle.filing_diff.earnings_release_8k_text is not None
    assert bundle.metadata.earnings_release_exhibit == "EX-99.1"
    memo = report_scaffold.render_memo(bundle)
    assert "| Section | Added | Removed | Modified |" in memo
    assert "- Earnings release text: exhibit EX-99.1; complete (" in memo
    assert re.search(r"\b(nan|NaN|None|null|inf|Infinity)\b", memo) is None
