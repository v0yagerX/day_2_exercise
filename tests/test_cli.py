"""Workstream D: Typer CLI (network-free; fetcher / pipeline are monkeypatched)."""

from __future__ import annotations

import io
import json
import os
import stat
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

import earnings_analyzer
from earnings_analyzer import cli, diff_engine, fetcher, pipeline, report_scaffold
from earnings_analyzer.models import (
    QUALITATIVE_SECTIONS,
    AnalysisBundle,
    AnalysisWarning,
    FetchResult,
)
from tests.bundle_factory import FETCHER_WARNING, make_bundle, make_fetch_result

ENV = {"COLUMNS": "200", "NO_COLOR": "1"}


@pytest.fixture(autouse=True)
def _umask_022() -> Iterator[None]:
    """Deterministic file modes for the permission assertions."""
    old = os.umask(0o022)
    yield
    os.umask(old)


def _render(renderable: Any) -> str:
    console = Console(width=200, no_color=True, record=True, file=io.StringIO())
    console.print(renderable)
    return console.export_text()


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class FakeBackend:
    """Records calls to ``fetcher.fetch_analysis_inputs`` / ``pipeline.assemble_bundle``."""

    def __init__(self, fetch_result: FetchResult, bundle: AnalysisBundle) -> None:
        self.fetch_result = fetch_result
        self.bundle = bundle
        self.fetch_calls: list[dict[str, Any]] = []
        self.assemble_calls: list[dict[str, Any]] = []

    def fetch(self, ticker: str, **kwargs: Any) -> FetchResult:
        self.fetch_calls.append({"ticker": ticker, **kwargs})
        return self.fetch_result

    def assemble(self, fetch: FetchResult, **kwargs: Any) -> AnalysisBundle:
        self.assemble_calls.append({"fetch": fetch, **kwargs})
        return self.bundle


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    fake = FakeBackend(make_fetch_result(), make_bundle())
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", fake.fetch)
    monkeypatch.setattr(pipeline, "assemble_bundle", fake.assemble)
    return fake


def _raiser(exc: BaseException):  # type: ignore[no-untyped-def]
    def fake(*args: Any, **kwargs: Any) -> Any:
        raise exc

    return fake


# ---------------------------------------------------------------------------
# help / version / option validation
# ---------------------------------------------------------------------------


def test_help_lists_commands(runner: CliRunner) -> None:
    result = runner.invoke(cli.app, ["--help"], env=ENV)
    assert result.exit_code == 0
    assert "earnings-analyzer" in result.output
    assert "fetch" in result.output and "build" in result.output
    assert "--version" in result.output and "--debug" in result.output


def test_no_args_shows_help(runner: CliRunner) -> None:
    result = runner.invoke(cli.app, [], env=ENV)
    assert "Usage" in result.output
    assert "build" in result.output


@pytest.mark.parametrize("command", ["build", "fetch"])
def test_command_help(runner: CliRunner, command: str) -> None:
    result = runner.invoke(cli.app, [command, "--help"], env=ENV)
    assert result.exit_code == 0
    for option in ("--form", "--refresh", "--include-amendments", "--transcript", "--cache-dir"):
        assert option in result.output
    if command == "build":
        for option in ("--out-dir", "--max-diffs", "--keywords-file", "--force"):
            assert option in result.output


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(cli.app, ["--version"], env=ENV)
    assert result.exit_code == 0
    assert result.output.strip() == f"earnings-analyzer {earnings_analyzer.__version__}"


@pytest.mark.parametrize("bad_form", ["8-K", "10-X", "annual"])
def test_invalid_form_rejected(runner: CliRunner, backend: FakeBackend, bad_form: str) -> None:
    result = runner.invoke(cli.app, ["build", "AMD", "--form", bad_form], env=ENV)
    assert result.exit_code == 2
    assert "--form" in result.output
    assert backend.fetch_calls == []


@pytest.mark.parametrize(
    ("given", "expected"), [("10-q", "10-Q"), ("10-K", "10-K"), ("AUTO", "auto")]
)
def test_form_choices_are_normalized(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path, given: str, expected: str
) -> None:
    result = runner.invoke(
        cli.app, ["build", "AMD", "--form", given, "--out-dir", str(tmp_path)], env=ENV
    )
    assert result.exit_code == 0, result.output
    assert backend.fetch_calls[0]["form"] == expected


def test_missing_transcript_file_rejected(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    result = runner.invoke(
        cli.app, ["build", "AMD", "--transcript", str(tmp_path / "nope.txt")], env=ENV
    )
    assert result.exit_code == 2
    assert "--transcript" in result.output
    assert backend.fetch_calls == []


def test_max_diffs_must_be_positive(runner: CliRunner, backend: FakeBackend) -> None:
    result = runner.invoke(cli.app, ["build", "AMD", "--max-diffs", "0"], env=ENV)
    assert result.exit_code == 2
    assert backend.fetch_calls == []


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def test_build_happy_path(runner: CliRunner, backend: FakeBackend, tmp_path: Path) -> None:
    transcript = tmp_path / "call.txt"
    transcript.write_text("Lisa Su: thank you.", encoding="utf-8")
    out_dir = tmp_path / "reports"
    result = runner.invoke(
        cli.app,
        [
            "build",
            "amd",
            "--out-dir",
            str(out_dir),
            "--transcript",
            str(transcript),
            "--max-diffs",
            "12",
            "--refresh",
            "--include-amendments",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
        env=ENV,
    )
    assert result.exit_code == 0, result.output

    call = backend.fetch_calls[0]
    assert call["ticker"] == "amd"
    assert call["form"] == "auto"
    assert call["refresh"] is True and call["include_amendments"] is True
    assert call["transcript_path"] == transcript
    assert call["cache_dir"] == tmp_path / "cache"
    assemble = backend.assemble_calls[0]
    assert assemble["fetch"] is backend.fetch_result
    assert assemble["max_diffs"] == 12 and assemble["radar"] is None

    bundle_path = out_dir / "AMD" / "2026-11-04_10-Q_bundle.json"
    memo_path = out_dir / "AMD" / "2026-11-04_10-Q_memo.md"
    assert bundle_path.is_file() and memo_path.is_file()
    assert AnalysisBundle.model_validate_json(bundle_path.read_text("utf-8")) == backend.bundle
    assert memo_path.read_text("utf-8") == report_scaffold.render_memo(backend.bundle)

    out = result.output
    for expected in (
        "ADVANCED MICRO DEVICES INC (AMD, CIK 2488)",
        "0000002488-26-000191",
        "10-Q filed 2026-08-05",  # prior sequential
        "10-Q filed 2025-11-05",  # prior year
        "8-K filed 2026-11-04",
        "$10.85B · QoQ +9.4% · YoY +17.3%",  # revenue
        "54.00% · YoY +200 bps",  # gross margin
        "14.93% · YoY +120 bps",  # operating margin
        "$0.88 · YoY +17.3%",  # diluted EPS
        "$2.00B",  # free cash flow
        "137.93%",  # FCF conversion
        "$4.09B",  # net cash
        "1.65B · YoY n/a",  # diluted shares (year-ago count missing)
        "1 of 5 triggered: ar_outpacing_revenue (1 insufficient data)",
        "6 added / 4 removed / 7 modified (17 total, 12 kept)",
        "2 added / 1 removed / 1 modified (4 total, 4 kept)",
        "2 warnings, 1 note (see Data Warnings in the memo)",
        "Q3 2026 · QoQ vs Q2 2026 · YoY vs Q3 2025",  # metrics period
        "8-K filed 2026-11-04 · EX-99.1",
        str(bundle_path),
        str(memo_path),
    ):
        assert expected in out, expected
    assert "unverified" not in out
    lines = out.splitlines()
    assert f"Bundle: {bundle_path}" in lines and f"Memo: {memo_path}" in lines
    assert lines.index(f"Bundle: {bundle_path}") + 1 == lines.index(f"Memo: {memo_path}")
    assert lines[-1].startswith("Next: run the analyze-earnings skill")
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o644 for p in (bundle_path, memo_path))


def test_build_plain_path_lines_are_never_wrapped(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    out_dir = tmp_path / ("very-long-reports-folder-name-" * 4) / "reports"
    result = runner.invoke(
        cli.app, ["build", "AMD", "--out-dir", str(out_dir)], env={**ENV, "COLUMNS": "40"}
    )
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"Bundle: {out_dir / 'AMD' / '2026-11-04_10-Q_bundle.json'}" in lines
    assert f"Memo: {out_dir / 'AMD' / '2026-11-04_10-Q_memo.md'}" in lines


def test_build_summary_marks_unverified_metrics_period() -> None:
    bundle = make_bundle()
    current = bundle.metadata.current_filing.model_copy(update={"fiscal_period_label": None})
    unverified = bundle.model_copy(
        update={
            "metadata": bundle.metadata.model_copy(update={"current_filing": current}),
            "financials": bundle.financials.model_copy(update={"current_period": "Q1 2027"}),
        }
    )
    artifacts = report_scaffold.artifact_paths(unverified, Path("reports"))
    text = _render(cli.render_build_summary(unverified, artifacts))
    assert "Metrics period" in text
    assert (
        "Q1 2027 · QoQ vs Q2 2026 · YoY vs Q3 2025 (unverified: newest statement column, may be "
        "an earlier period)"
    ) in text
    differs = bundle.model_copy(
        update={"financials": bundle.financials.model_copy(update={"current_period": "Q2 2026"})}
    )
    assert "(differs from the filing's fiscal period Q3 2026)" in _render(
        cli.render_build_summary(differs, artifacts)
    )


def test_build_summary_flags_sequential_comparator_two_quarters_back() -> None:
    bundle = make_bundle()
    spans = AnalysisWarning(
        source="fetcher",
        code="sequential_spans_annual_report",
        message="The sequential narrative diff compares against the 10-Q two quarters back.",
        severity="info",
    )
    meta = bundle.metadata.model_copy(
        update={"earnings_release_truncated": True, "transcript_truncated": True}
    )
    flagged = bundle.model_copy(update={"warnings": [*bundle.warnings, spans], "metadata": meta})
    text = _render(
        cli.render_build_summary(flagged, report_scaffold.artifact_paths(flagged, Path("r")))
    )
    assert "two quarters back (the 10-K in between is not diffed)" in text
    assert "EX-99.1 · text truncated" in text
    assert "2026-11-04_q3_call.txt (text truncated)" in text
    assert "2 warnings, 2 notes" in text


def test_build_annual_summary(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeBackend(make_fetch_result("10-K"), make_bundle("10-K"))
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", fake.fetch)
    monkeypatch.setattr(pipeline, "assemble_bundle", fake.assemble)
    result = runner.invoke(
        cli.app, ["build", "AMD", "--form", "10-K", "--out-dir", str(tmp_path)], env=ENV
    )
    assert result.exit_code == 0, result.output
    assert "QoQ" not in result.output
    assert "Prior 10-K" in result.output
    assert "n/a (10-K: the sequential diff is year over year)" in result.output
    assert (tmp_path / "AMD" / "2026-02-04_10-K_memo.md").is_file()


def test_build_keeps_filled_memo_and_force_overwrites(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    args = ["build", "AMD", "--out-dir", str(tmp_path)]
    assert runner.invoke(cli.app, args, env=ENV).exit_code == 0
    memo_path = tmp_path / "AMD" / "2026-11-04_10-Q_memo.md"
    filled = memo_path.read_text("utf-8").replace(
        report_scaffold.placeholder_block("executive_verdict"), "**Verdict:** strong quarter."
    )
    memo_path.write_text(filled, encoding="utf-8")

    kept = runner.invoke(cli.app, args, env=ENV)
    assert kept.exit_code == 0, kept.output
    assert "kept: already contains Claude's analysis; use --force" in kept.output
    assert memo_path.read_text("utf-8") == filled
    assert kept.output.splitlines()[-1] == (
        "Next: run the analyze-earnings skill in Claude Code to fill the pending sections "
        "(financial_quality, diff_audit, kpi_guidance, bear_bull, questions) of "
        "2026-11-04_10-Q_memo.md."
    )

    forced = runner.invoke(cli.app, [*args, "--force"], env=ENV)
    assert forced.exit_code == 0, forced.output
    assert "kept:" not in forced.output
    assert memo_path.read_text("utf-8") == report_scaffold.render_memo(backend.bundle)


def _fill_memo(memo_path: Path) -> str:
    text = memo_path.read_text("utf-8")
    for section_id, _ in QUALITATIVE_SECTIONS:
        text = text.replace(
            report_scaffold.placeholder_block(section_id), f"- Analysis for {section_id}."
        )
    memo_path.write_text(text, encoding="utf-8")
    return text


def test_build_complete_memo_has_nothing_to_do(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    args = ["build", "AMD", "--out-dir", str(tmp_path)]
    assert runner.invoke(cli.app, args, env=ENV).exit_code == 0
    memo_path = tmp_path / "AMD" / "2026-11-04_10-Q_memo.md"
    bundle_path = memo_path.with_name("2026-11-04_10-Q_bundle.json")
    filled = _fill_memo(memo_path)
    bundle_bytes = bundle_path.read_bytes()
    # a later same-input run (new timestamp) keeps both files
    backend.bundle = backend.bundle.model_copy(
        update={
            "metadata": backend.bundle.metadata.model_copy(
                update={"generated_at": datetime(2026, 11, 6, 8, 0, tzinfo=UTC)}
            )
        }
    )
    result = runner.invoke(cli.app, args, env=ENV)
    assert result.exit_code == 0, result.output
    assert "kept: already contains Claude's analysis" in result.output
    assert result.output.splitlines()[-1] == "Memo already complete; nothing to do."
    assert "Next:" not in result.output
    assert memo_path.read_text("utf-8") == filled
    assert bundle_path.read_bytes() == bundle_bytes


def test_build_refuses_rebuild_that_would_desync_filled_memo(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    args = ["build", "AMD", "--out-dir", str(tmp_path)]
    assert runner.invoke(cli.app, args, env=ENV).exit_code == 0
    memo_path = tmp_path / "AMD" / "2026-11-04_10-Q_memo.md"
    bundle_path = memo_path.with_name("2026-11-04_10-Q_bundle.json")
    filled = _fill_memo(memo_path)
    bundle_bytes = bundle_path.read_bytes()
    bundle = backend.bundle
    backend.bundle = bundle.model_copy(
        update={
            "metadata": bundle.metadata.model_copy(update={"max_diffs": 5}),
            "filing_diff": bundle.filing_diff.model_copy(
                update={"diffs": bundle.filing_diff.diffs[:5]}
            ),
        }
    )
    result = runner.invoke(cli.app, [*args, "--max-diffs", "5"], env=ENV)
    assert result.exit_code == 1, result.output
    out = result.output
    assert "Memo was written from a different bundle" in out
    assert "17 before cap, 5 retained" in out
    assert "--force" in out and "discards the analysis" in out
    assert "Move or rename the memo" in out
    assert "Traceback" not in out and "StaleMemoError" not in out
    assert memo_path.read_text("utf-8") == filled
    assert bundle_path.read_bytes() == bundle_bytes

    forced = runner.invoke(cli.app, [*args, "--max-diffs", "5", "--force"], env=ENV)
    assert forced.exit_code == 0, forced.output
    assert AnalysisBundle.model_validate_json(bundle_path.read_text("utf-8")) == backend.bundle


def test_build_with_keywords_file(runner: CliRunner, backend: FakeBackend, tmp_path: Path) -> None:
    keywords = tmp_path / "radar.json"
    keywords.write_text(json.dumps(["export controls", "GPU"]), encoding="utf-8")
    sentinel = {"export controls": ["export controls?"], "GPU": ["GPUs?"]}
    loaded: list[Path] = []

    def fake_load_radar(path: Path) -> dict[str, list[str]]:
        loaded.append(Path(path))
        return sentinel

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(diff_engine, "load_radar", fake_load_radar, raising=False)
        result = runner.invoke(
            cli.app,
            ["build", "AMD", "--keywords-file", str(keywords), "--out-dir", str(tmp_path)],
            env=ENV,
        )
    assert result.exit_code == 0, result.output
    assert loaded == [keywords]
    assert backend.assemble_calls[0]["radar"] is sentinel


def test_build_invalid_keywords_file(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path
) -> None:
    keywords = tmp_path / "radar.json"
    keywords.write_text("{not json", encoding="utf-8")

    def fake_load_radar(path: Path) -> Any:
        raise ValueError(f"radar file {path} is not valid JSON")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(diff_engine, "load_radar", fake_load_radar, raising=False)
        result = runner.invoke(cli.app, ["build", "AMD", "--keywords-file", str(keywords)], env=ENV)
    assert result.exit_code == 2
    assert "not valid JSON" in result.output
    assert backend.fetch_calls == []


def test_build_keywords_file_without_load_radar(
    runner: CliRunner, backend: FakeBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keywords = tmp_path / "radar.json"
    keywords.write_text('["tariff"]', encoding="utf-8")
    monkeypatch.delattr(diff_engine, "load_radar", raising=False)
    result = runner.invoke(cli.app, ["build", "AMD", "--keywords-file", str(keywords)], env=ENV)
    assert result.exit_code == 2
    assert "load_radar" in result.output
    assert backend.fetch_calls == []


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------


def test_fetch_prints_summary(runner: CliRunner, backend: FakeBackend, tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app, ["fetch", "AMD", "--form", "10-Q", "--cache-dir", str(tmp_path)], env=ENV
    )
    assert result.exit_code == 0, result.output
    assert backend.fetch_calls[0]["form"] == "10-Q"
    assert backend.assemble_calls == []
    out = result.output
    for expected in (
        "earnings-analyzer fetch: AMD",
        "0000002488-26-000191",
        "Risk Factors, MD&A",
        "Q3 2026 … Q4 2024 (income 8, balance sheet 8, cash flow missing)",
        "FY 2025 … FY 2023 (income 3, balance sheet missing, cash flow missing)",
        "items 2.02, 9.01 · EX-99.1",
        "auto_discovered",
        str(tmp_path / "AMD"),
        "1 warning, 0 notes",
        "  - [fetcher:fiscal_period_label_unverified]",
    ):
        assert expected in out, expected
    assert not any(tmp_path.iterdir())  # fetch writes no reports


def test_fetch_summary_windows_safe_cache_path_and_notes(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    note = AnalysisWarning(
        source="fetcher",
        code="transcript_not_found",
        message="No transcript supplied.",
        severity="info",
    )
    fetched = make_fetch_result(warnings=[FETCHER_WARNING, note]).model_copy(
        update={"ticker": "CON"}
    )
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", lambda *a, **k: fetched)
    result = runner.invoke(cli.app, ["fetch", "CON", "--cache-dir", str(tmp_path)], env=ENV)
    assert result.exit_code == 0, result.output
    assert str(tmp_path / "_CON") in result.output
    assert "1 warning, 1 note" in result.output
    assert "  - note [fetcher:transcript_not_found] No transcript supplied." in result.output


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["build", "fetch"])
def test_identity_error_exit_code_2(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        fetcher.validate_identity(None)  # the real error + message

    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", fail)
    result = runner.invoke(cli.app, [command, "AMD"], env=ENV)
    assert result.exit_code == 2
    assert "SEC EDGAR identity required" in result.output
    assert 'export EDGAR_IDENTITY="' in result.output
    assert "Traceback" not in result.output


def test_identity_error_message_gets_export_hint(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        fetcher, "fetch_analysis_inputs", _raiser(fetcher.EdgarIdentityError("no identity"))
    )
    result = runner.invoke(cli.app, ["build", "AMD"], env=ENV)
    assert result.exit_code == 2
    assert "no identity" in result.output
    assert cli.EXPORT_IDENTITY_COMMAND in result.output


@pytest.mark.parametrize("command", ["build", "fetch"])
def test_fetch_error_exit_code_1(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    message = "Unknown ticker 'ZZZZ': SEC EDGAR has no company registered under it."
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", _raiser(fetcher.FetchError(message)))
    result = runner.invoke(cli.app, [command, "ZZZZ"], env=ENV)
    assert result.exit_code == 1
    assert "SEC fetch failed" in result.output
    assert "Unknown ticker 'ZZZZ'" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", ["build", "fetch"])
@pytest.mark.parametrize(
    "message",
    [
        "Invalid ticker 'AM D': use letters, digits, '.' or '-' (e.g. AMD, BRK-B).",
        "Transcript file is empty: call.md",
    ],
)
def test_input_error_exit_code_2(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, command: str, message: str
) -> None:
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", _raiser(fetcher.InputError(message)))
    result = runner.invoke(cli.app, [command, "AM D"], env=ENV)
    assert result.exit_code == 2
    assert "Invalid input" in result.output
    assert "SEC fetch failed" not in result.output
    assert message.split(":")[0] in result.output
    assert "Traceback" not in result.output


def test_keyboard_interrupt_exit_130(runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", _raiser(KeyboardInterrupt()))
    result = runner.invoke(cli.app, ["build", "AMD"], env=ENV)
    assert result.exit_code == 130
    assert "Interrupted" in result.output


def test_unexpected_error_is_concise_with_debug_hint(
    runner: CliRunner, backend: FakeBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pipeline, "assemble_bundle", _raiser(RuntimeError("boom in metrics")))
    result = runner.invoke(cli.app, ["build", "AMD", "--out-dir", str(tmp_path)], env=ENV)
    assert result.exit_code == 1
    assert "RuntimeError: boom in metrics" in result.output
    assert "--debug" in result.output
    assert "Traceback" not in result.output
    assert not (tmp_path / "AMD").exists()


@pytest.mark.parametrize(
    "args",
    [["--debug", "build", "AMD"], ["build", "AMD", "--debug"]],
)
def test_debug_flag_shows_traceback(
    runner: CliRunner,
    backend: FakeBackend,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    args: list[str],
) -> None:
    monkeypatch.setattr(cli, "_enable_debug_logging", lambda: None)
    monkeypatch.setattr(pipeline, "assemble_bundle", _raiser(RuntimeError("boom in metrics")))
    result = runner.invoke(cli.app, [*args, "--out-dir", str(tmp_path)], env=ENV)
    assert result.exit_code == 1
    assert "Traceback" in result.output
    assert "boom in metrics" in result.output


def test_reflow_joins_prose_but_keeps_commands() -> None:
    text = (
        "SEC EDGAR identity problem: not set.\n"
        "\n"
        "The SEC requires every automated client to identify itself with a name and a\n"
        "contact email address.\n"
        "\n"
        "Fix it with either:\n"
        '  1. export EDGAR_IDENTITY="Your Name your.email@example.com"\n'
        "  2. cp .env.example .env\n"
    )
    assert cli.reflow(text).splitlines() == [
        "SEC EDGAR identity problem: not set.",
        "",
        "The SEC requires every automated client to identify itself with a name and a "
        "contact email address.",
        "",
        "Fix it with either:",
        '  1. export EDGAR_IDENTITY="Your Name your.email@example.com"',
        "  2. cp .env.example .env",
    ]


def test_main_entry_point_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["earnings-analyzer", "--version"])
    with pytest.raises(SystemExit) as excinfo:
        cli.main()
    assert excinfo.value.code in (0, None)
    assert earnings_analyzer.__version__ in capsys.readouterr().out


def test_os_error_is_reported_without_traceback(
    runner: CliRunner, backend: FakeBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        report_scaffold, "write_artifacts", _raiser(PermissionError(13, "Permission denied"))
    )
    result = runner.invoke(cli.app, ["build", "AMD", "--out-dir", str(tmp_path)], env=ENV)
    assert result.exit_code == 1
    assert "I/O error" in result.output and "Permission denied" in result.output
    assert "Traceback" not in result.output
