"""Workstream D: Typer CLI (network-free; fetcher / pipeline are monkeypatched)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import earnings_analyzer
from earnings_analyzer import cli, diff_engine, fetcher, pipeline, report_scaffold
from earnings_analyzer.models import AnalysisBundle, FetchResult
from tests.bundle_factory import make_bundle, make_fetch_result

ENV = {"COLUMNS": "200", "NO_COLOR": "1"}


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
        "3 (see Data Warnings in the memo)",
        str(bundle_path),
        str(memo_path),
    ):
        assert expected in out, expected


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

    forced = runner.invoke(cli.app, [*args, "--force"], env=ENV)
    assert forced.exit_code == 0, forced.output
    assert "kept:" not in forced.output
    assert memo_path.read_text("utf-8") == report_scaffold.render_memo(backend.bundle)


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
        "[fetcher:fiscal_period_label_unverified]",
    ):
        assert expected in out, expected
    assert not any(tmp_path.iterdir())  # fetch writes no reports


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
