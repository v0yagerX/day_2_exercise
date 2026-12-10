"""Typer CLI exposed as ``earnings-analyzer`` (Workstream D).

Commands::

    earnings-analyzer fetch TICKER [--form 10-Q|10-K|auto] [--refresh] [--include-amendments]
                                   [--transcript PATH] [--cache-dir PATH]
    earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form ...]
                                   [--refresh] [--include-amendments] [--max-diffs N]
                                   [--keywords-file PATH] [--force] [--cache-dir PATH]

Global options: ``--version`` and ``--debug`` (full tracebacks + debug logging).

Exit codes: 0 success, 1 fetch/unexpected error or a filled memo that no longer matches the
rebuilt bundle, 2 usage, invalid input or SEC identity error, 130 when interrupted.

After its summary table, ``build`` prints two plain, never-wrapped lines ``Bundle: <path>`` and
``Memo: <path>`` (for scripts and the skill), then the next step. All numbers shown are
formatted with ``report_scaffold.format_value`` / ``format_delta`` from values already in the
bundle; the CLI computes nothing itself.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import earnings_analyzer
from earnings_analyzer import diff_engine, fetcher, pipeline, report_scaffold
from earnings_analyzer.diff_engine import DEFAULT_MAX_DIFFS, Radar
from earnings_analyzer.models import (
    AnalysisBundle,
    AnalysisWarning,
    FetchResult,
    FilingDiffResult,
    FilingRef,
    FormChoice,
    ReportArtifacts,
    StatementTable,
    fs_safe_component,
)
from earnings_analyzer.report_scaffold import format_delta, format_value

logger = logging.getLogger(__name__)

EXPORT_IDENTITY_COMMAND = 'export EDGAR_IDENTITY="Your Name your.email@example.com"'
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130

app = typer.Typer(
    name="earnings-analyzer",
    help=(
        "Automated Earnings & SEC Filing Diff Analyzer. Python fetches SEC filings, computes "
        "every metric and diffs the narrative deterministically; the analyze-earnings Claude "
        "Code skill then writes the qualitative memo sections from the generated bundle."
    ),
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

# ---------------------------------------------------------------------------
# Shared option types
# ---------------------------------------------------------------------------

TickerArg = Annotated[
    str,
    typer.Argument(metavar="TICKER", help="Stock ticker, e.g. AMD or BRK-B.", show_default=False),
]
FormOpt = Annotated[
    FormChoice,
    typer.Option(
        "--form",
        case_sensitive=False,
        help="Filing to analyze: auto (newest 10-Q or 10-K), 10-Q or 10-K.",
    ),
]
RefreshOpt = Annotated[
    bool, typer.Option("--refresh", help="Ignore the local cache and re-download from SEC EDGAR.")
]
AmendmentsOpt = Annotated[
    bool,
    typer.Option("--include-amendments", help="Also consider 10-Q/A and 10-K/A amendments."),
]
TranscriptOpt = Annotated[
    Path | None,
    typer.Option(
        "--transcript",
        metavar="PATH",
        exists=True,
        dir_okay=False,
        readable=True,
        help=(
            "Earnings-call transcript (.txt/.md). Default: newest file in "
            "data/transcripts/{TICKER}/ if any."
        ),
    ),
]
CacheDirOpt = Annotated[
    Path,
    typer.Option("--cache-dir", metavar="PATH", file_okay=False, help="Local SEC payload cache."),
]
DebugOpt = Annotated[
    bool, typer.Option("--debug", help="Show full tracebacks and debug logging on errors.")
]


# ---------------------------------------------------------------------------
# Consoles, logging and error handling
# ---------------------------------------------------------------------------


def _stdout() -> Console:
    # Created per command so the console writes to the *current* sys.stdout (CliRunner-safe).
    return Console(highlight=False)


def _stderr() -> Console:
    return Console(stderr=True, highlight=False)


_DEBUG_HANDLER_FLAG = "_earnings_analyzer_cli_handler"


def _enable_debug_logging() -> None:
    """Send this package's DEBUG logs to stderr (idempotent)."""
    package_logger = logging.getLogger("earnings_analyzer")
    package_logger.setLevel(logging.DEBUG)
    if any(getattr(h, _DEBUG_HANDLER_FLAG, False) for h in package_logger.handlers):
        return
    handler = RichHandler(console=_stderr(), show_path=False, show_time=False)
    setattr(handler, _DEBUG_HANDLER_FLAG, True)
    package_logger.addHandler(handler)


def _debug_requested(ctx: typer.Context, local_flag: bool) -> bool:
    if local_flag:
        _enable_debug_logging()
        return True
    obj = ctx.obj if isinstance(ctx.obj, dict) else {}
    return bool(obj.get("debug", False))


def reflow(text: str) -> str:
    """Join hard-wrapped prose lines so Rich can re-wrap them to the terminal width.

    Blank lines, indented lines (commands, list items) and lines after a ``:`` keep their
    breaks, so copy-pasteable commands stay on one line.
    """
    out: list[str] = []
    for line in text.strip().splitlines():
        line = line.rstrip()
        previous = out[-1] if out else ""
        joinable = bool(
            previous
            and line
            and not line[0].isspace()
            and not previous[0].isspace()
            and not previous.endswith(":")
        )
        if joinable:
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def _identity_message(exc: BaseException) -> str:
    message = str(exc).strip() or "EDGAR_IDENTITY is not configured."
    if "export EDGAR_IDENTITY=" not in message:
        message += f"\n\nSet it, then re-run:\n  {EXPORT_IDENTITY_COMMAND}"
    return message


#: Changed generated lines listed in the stale-memo panel.
STALE_LINES_SHOWN = 8


def _stale_memo_message(exc: report_scaffold.StaleMemoError) -> str:
    """Panel text for ``StaleMemoError``: what differs and the two ways forward."""
    shown = [
        line if len(line) <= 160 else line[:159] + "…"
        for line in exc.changed_lines[:STALE_LINES_SHOWN]
    ]
    more = len(exc.changed_lines) - len(shown)
    lines = [
        f"{exc.memo_path} already contains Claude's analysis, but the tables and figures it "
        "was written from no longer match this build (for example after --max-diffs, "
        "--keywords-file, --refresh or a tool upgrade). Nothing was written; the memo and its "
        "bundle are unchanged.",
        "",
        "Lines this build generates that the memo does not contain:",
        *(f"  {line}" for line in shown),
    ]
    if more > 0:
        lines.append(f"  ... and {more} more")
    lines += [
        "",
        "Choose one:",
        "  1. Re-run with --force to regenerate the memo (this discards the analysis).",
        "  2. Move or rename the memo, then re-run build to get a fresh memo.",
    ]
    return "\n".join(lines)


@contextlib.contextmanager
def _friendly_errors(debug: bool) -> Iterator[None]:
    """Map expected failures to friendly panels and stable exit codes."""
    err = _stderr()
    try:
        yield
    except (typer.Exit, typer.Abort, typer.TyperException):
        raise
    except fetcher.EdgarIdentityError as exc:
        err.print(
            Panel(
                Text(reflow(_identity_message(exc))),
                title="SEC EDGAR identity required",
                title_align="left",
                border_style="red",
            )
        )
        if debug:
            err.print_exception()
        raise typer.Exit(EXIT_USAGE) from None
    except fetcher.InputError as exc:
        err.print(
            Panel(
                Text(reflow(str(exc))),
                title="Invalid input",
                title_align="left",
                border_style="red",
            )
        )
        if debug:
            err.print_exception()
        raise typer.Exit(EXIT_USAGE) from None
    except report_scaffold.StaleMemoError as exc:
        err.print(
            Panel(
                Text(_stale_memo_message(exc)),
                title="Memo was written from a different bundle",
                title_align="left",
                border_style="red",
            )
        )
        if debug:
            err.print_exception()
        raise typer.Exit(EXIT_ERROR) from None
    except fetcher.FetchError as exc:
        err.print(
            Panel(
                Text(reflow(str(exc))),
                title="SEC fetch failed",
                title_align="left",
                border_style="red",
            )
        )
        if debug:
            err.print_exception()
        raise typer.Exit(EXIT_ERROR) from None
    except KeyboardInterrupt:
        err.print(Text("Interrupted.", style="yellow"))
        raise typer.Exit(EXIT_INTERRUPTED) from None
    except OSError as exc:
        if debug:
            err.print_exception()
        else:
            err.print(Text(f"I/O error: {exc}", style="bold red"))
            err.print(Text("Check the paths and permissions, or re-run with --debug."))
        raise typer.Exit(EXIT_ERROR) from None
    except Exception as exc:
        if debug:
            err.print_exception()
        else:
            err.print(Text(f"Error: {type(exc).__name__}: {exc}", style="bold red"))
            err.print(
                Text(
                    "This is unexpected. Re-run with --debug "
                    "(e.g. earnings-analyzer --debug build TICKER) to see the full traceback."
                )
            )
        raise typer.Exit(EXIT_ERROR) from None


@contextlib.contextmanager
def _status(console: Console, message: str) -> Iterator[None]:
    """A spinner on interactive terminals only (keeps captured output clean)."""
    if console.is_terminal:
        with console.status(message):
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# Root callback
# ---------------------------------------------------------------------------


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"earnings-analyzer {earnings_analyzer.__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
    debug: DebugOpt = False,
) -> None:
    """Automated Earnings & SEC Filing Diff Analyzer."""
    ctx.obj = {"debug": debug}
    if debug:
        _enable_debug_logging()


# ---------------------------------------------------------------------------
# Rendering helpers (formatting only)
# ---------------------------------------------------------------------------


def _filing_text(ref: FilingRef | None, *, accession: bool = False) -> str:
    if ref is None:
        return "not found"
    parts = [f"{ref.form} filed {ref.filing_date.isoformat()}"]
    period = ref.fiscal_period_label
    if ref.period_of_report is not None and not ref.form.upper().startswith("8-K"):
        end = ref.period_of_report.isoformat()
        period = f"{period} (ended {end})" if period else f"ended {end}"
    if period:
        parts.append(f"period {period}")
    if accession:
        parts.append(ref.accession_number)
    return " · ".join(parts)


def _metric_text(bundle: AnalysisBundle, key: str, *, qoq: bool = False, yoy: bool = False) -> str:
    metric = bundle.financials.metric(key)
    if metric is None:
        return "n/a"
    parts = [format_value(metric.current, metric.unit)]
    if qoq and bundle.financials.period_basis == "quarterly":
        parts.append(f"QoQ {format_delta(metric.qoq_delta, metric.delta_unit)}")
    if yoy:
        parts.append(f"YoY {format_delta(metric.yoy_delta, metric.delta_unit)}")
    return " · ".join(parts)


def _diff_text(result: FilingDiffResult | None, missing: str) -> str:
    if result is None:
        return missing
    if result.prior_filing is None:
        return "no prior filing to compare"
    counts = result.diff_counts

    def count(key: str) -> str:
        value = counts.get(key)
        return "n/a" if value is None else str(value)

    return (
        f"{count('added')} added / {count('removed')} removed / {count('modified')} modified "
        f"({result.total_diffs_before_cap} total, {len(result.diffs)} kept)"
    )


def _flags_text(bundle: AnalysisBundle) -> str:
    flags = bundle.financials.quality_flags
    triggered = [f.code for f in flags if f.status == "triggered"]
    insufficient = sum(1 for f in flags if f.status == "insufficient_data")
    text = f"{len(triggered)} of {len(flags)} triggered"
    if triggered:
        text += ": " + ", ".join(triggered)
    if insufficient:
        text += f" ({insufficient} insufficient data)"
    return text


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _warnings_text(warnings: list[AnalysisWarning]) -> str:
    """``"2 warnings, 1 note"``: data-quality warnings vs benign ``info`` notes."""
    notes = sum(1 for w in warnings if w.severity == "info")
    return f"{_plural(len(warnings) - notes, 'warning')}, {_plural(notes, 'note')}"


def _metrics_period_text(bundle: AnalysisBundle) -> Text:
    """Statement column the metrics use, with QoQ / YoY comparison columns; flagged in yellow
    when it is not verified to be the current filing's own fiscal period."""
    fin = bundle.financials
    label = bundle.metadata.current_filing.fiscal_period_label
    column = fin.current_period
    text = Text(column or "n/a")
    if fin.period_basis == "quarterly":
        text.append(f" · QoQ vs {fin.prior_qoq_period or 'n/a'}")
    text.append(f" · YoY vs {fin.prior_yoy_period or 'n/a'}")
    if column is not None and label is None:
        text.append(" (unverified: newest statement column, may be an earlier period)", "yellow")
    elif column is not None and label != column:
        text.append(f" (differs from the filing's fiscal period {label})", "yellow")
    return text


def _summary_table(title: str) -> Table:
    table = Table(title=title, title_justify="left", show_header=True, header_style="bold")
    table.add_column("Item", style="bold", no_wrap=True)
    table.add_column("Value", overflow="fold")
    return table


def render_build_summary(
    bundle: AnalysisBundle, artifacts: ReportArtifacts, *, memo_kept: bool | None = None
) -> Table:
    """Concise Rich table describing one ``build`` run.

    ``memo_kept`` defaults to ``artifacts.memo_preserved``.
    """
    meta = bundle.metadata
    annual = meta.period_basis == "annual"
    kept = artifacts.memo_preserved if memo_kept is None else memo_kept
    table = _summary_table(f"earnings-analyzer build: {meta.ticker}")
    table.add_row("Company", f"{meta.company_name} ({meta.ticker}, CIK {meta.cik})")
    table.add_row("Current filing", _filing_text(meta.current_filing, accession=True))
    prior = _filing_text(meta.prior_sequential_filing)
    if report_scaffold.sequential_spans_annual_report(bundle):
        prior += " · two quarters back (the 10-K in between is not diffed)"
    table.add_row("Prior 10-K" if annual else "Prior 10-Q (sequential)", prior)
    if not annual:
        table.add_row("Prior-year 10-Q (YoY)", _filing_text(meta.prior_year_filing))
    release = _filing_text(meta.earnings_release_filing)
    if meta.earnings_release_filing is not None:
        if meta.earnings_release_exhibit:
            release += f" · {meta.earnings_release_exhibit}"
        if meta.earnings_release_truncated:
            release += " · text truncated"
    table.add_row("8-K earnings release", release)
    transcript = meta.transcript_path or "none"
    if meta.transcript_path and meta.transcript_truncated:
        transcript += " (text truncated)"
    table.add_row("Transcript", transcript)
    table.add_section()
    table.add_row("Metrics period", _metrics_period_text(bundle))
    table.add_row("Revenue", _metric_text(bundle, "revenue", qoq=True, yoy=True))
    table.add_row("Gross margin", _metric_text(bundle, "gross_margin", yoy=True))
    table.add_row("Operating margin", _metric_text(bundle, "operating_margin", yoy=True))
    table.add_row("Diluted EPS", _metric_text(bundle, "eps_diluted", yoy=True))
    table.add_row("Free cash flow", _metric_text(bundle, "free_cash_flow"))
    table.add_row("FCF conversion", _metric_text(bundle, "fcf_conversion"))
    table.add_row("Net cash / (debt)", _metric_text(bundle, "net_cash"))
    table.add_row("Diluted shares", _metric_text(bundle, "diluted_shares", yoy=True))
    table.add_section()
    table.add_row("Quality flags", _flags_text(bundle))
    table.add_row("Diff (sequential)", _diff_text(bundle.filing_diff, "n/a"))
    table.add_row(
        "Diff (YoY)",
        _diff_text(
            bundle.filing_diff_yoy,
            "n/a (10-K: the sequential diff is year over year)"
            if annual
            else "no prior-year 10-Q to compare",
        ),
    )
    table.add_row("Warnings", f"{_warnings_text(bundle.warnings)} (see Data Warnings in the memo)")
    table.add_section()
    table.add_row("Bundle", str(artifacts.bundle_path))
    memo = str(artifacts.memo_path)
    if kept:
        memo += " (kept: already contains Claude's analysis; use --force to regenerate)"
    table.add_row("Memo", memo)
    return table


def _periods_text(tables: dict[str, StatementTable | None]) -> str:
    present = {name: t for name, t in tables.items() if t is not None and t.periods}
    if not present:
        return "missing"
    periods = next(iter(present.values())).periods
    span = periods[0] if len(periods) == 1 else f"{periods[0]} … {periods[-1]}"
    counts = ", ".join(
        f"{name} {len(t.periods)}" if t is not None else f"{name} missing"
        for name, t in tables.items()
    )
    return f"{span} ({counts})"


def render_fetch_summary(result: FetchResult, cache_dir: Path) -> Table:
    """Small Rich table describing what ``fetch`` found."""
    annual = pipeline.period_basis_for_form(result.current.filing.form) == "annual"
    table = _summary_table(f"earnings-analyzer fetch: {result.ticker}")
    table.add_row("Company", f"{result.company_name} ({result.ticker}, CIK {result.cik})")
    table.add_row("Current filing", _filing_text(result.current.filing, accession=True))
    sections = ", ".join(result.current.sections) or "none extracted"
    table.add_row("Narrative sections", sections)
    table.add_row(
        "Prior 10-K" if annual else "Prior 10-Q (sequential)",
        _filing_text(result.prior_sequential.filing if result.prior_sequential else None),
    )
    if not annual:
        table.add_row(
            "Prior-year 10-Q (YoY)",
            _filing_text(result.prior_year.filing if result.prior_year else None),
        )
    st = result.statements
    table.add_row(
        "Quarterly statements",
        _periods_text(
            {
                "income": st.income_quarterly,
                "balance sheet": st.balance_sheet_quarterly,
                "cash flow": st.cash_flow_quarterly,
            }
        ),
    )
    table.add_row(
        "Annual statements",
        _periods_text(
            {
                "income": st.income_annual,
                "balance sheet": st.balance_sheet_annual,
                "cash flow": st.cash_flow_annual,
            }
        ),
    )
    release = result.earnings_release
    if release is None:
        table.add_row("8-K earnings release", "not found")
    else:
        details = [_filing_text(release.filing)]
        if release.items:
            details.append("items " + ", ".join(release.items))
        if release.exhibit:
            details.append(release.exhibit)
        details.append(
            f"{len(release.text):,} chars" + (" (truncated)" if release.truncated else "")
        )
        table.add_row("8-K earnings release", " · ".join(details))
    transcript = result.transcript
    table.add_row(
        "Transcript",
        "none"
        if transcript is None
        else f"{transcript.path} ({transcript.source}, {len(transcript.text):,} chars)",
    )
    cache_note = " (served from cache)" if result.from_cache else ""
    table.add_row("Cache", f"{Path(cache_dir) / fs_safe_component(result.ticker)}{cache_note}")
    table.add_row("Warnings", _warnings_text(result.warnings))
    return table


def _print_warnings(console: Console, warnings: list[AnalysisWarning]) -> None:
    """Data-quality warnings in yellow, benign notes dimmed."""
    for warning in warnings:
        if warning.severity == "info":
            console.print(Text(f"  - note {warning}", style="dim"))
        else:
            console.print(Text(f"  - {warning}", style="yellow"))


def _print_plain(console: Console, text: str) -> None:
    """One plain line, never wrapped or highlighted (stable for scripts and the skill)."""
    console.print(Text(text), soft_wrap=True, highlight=False)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _load_radar(path: Path) -> Radar:
    """Custom keyword radar via ``diff_engine.load_radar`` (usage error when unavailable)."""
    loader: Any = getattr(diff_engine, "load_radar", None)
    if loader is None:
        raise typer.BadParameter(
            "custom keyword files are not supported by this build (diff_engine.load_radar is "
            "missing).",
            param_hint="--keywords-file",
        )
    try:
        radar: Radar = loader(path)
    except NotImplementedError:
        raise typer.BadParameter(
            "custom keyword files are not supported by this build yet.",
            param_hint="--keywords-file",
        ) from None
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--keywords-file") from None
    return radar


@app.command("fetch")
def fetch_command(
    ctx: typer.Context,
    ticker: TickerArg,
    form: FormOpt = "auto",
    refresh: RefreshOpt = False,
    include_amendments: AmendmentsOpt = False,
    transcript: TranscriptOpt = None,
    cache_dir: CacheDirOpt = fetcher.DEFAULT_CACHE_DIR,
    debug: DebugOpt = False,
) -> None:
    """Fetch (or load from cache) the latest filing, its comparables, statements, 8-K and
    transcript, and show what was found. Writes only the local cache."""
    debug = _debug_requested(ctx, debug)
    console = _stdout()
    with _friendly_errors(debug):
        with _status(console, f"Fetching {ticker.upper()} from SEC EDGAR..."):
            result = fetcher.fetch_analysis_inputs(
                ticker,
                form=form,
                include_amendments=include_amendments,
                refresh=refresh,
                transcript_path=transcript,
                cache_dir=cache_dir,
            )
        console.print(render_fetch_summary(result, cache_dir))
        _print_warnings(console, result.warnings)


@app.command("build")
def build_command(
    ctx: typer.Context,
    ticker: TickerArg,
    transcript: TranscriptOpt = None,
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out-dir", metavar="PATH", file_okay=False, help="Root folder for the reports."
        ),
    ] = Path("reports"),
    form: FormOpt = "auto",
    refresh: RefreshOpt = False,
    include_amendments: AmendmentsOpt = False,
    max_diffs: Annotated[
        int,
        typer.Option(
            "--max-diffs", min=1, help="Keep at most this many ranked diffs per comparison."
        ),
    ] = DEFAULT_MAX_DIFFS,
    keywords_file: Annotated[
        Path | None,
        typer.Option(
            "--keywords-file",
            metavar="PATH",
            exists=True,
            dir_okay=False,
            readable=True,
            help='Custom radar: JSON {"topic": ["regex", ...]} or a JSON list of keywords.',
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Regenerate the memo even if Claude already filled in sections."
        ),
    ] = False,
    cache_dir: CacheDirOpt = fetcher.DEFAULT_CACHE_DIR,
    debug: DebugOpt = False,
) -> None:
    """Fetch, compute metrics and diffs, and write {date}_{form}_bundle.json + _memo.md under
    OUT_DIR/TICKER/."""
    debug = _debug_requested(ctx, debug)
    radar = _load_radar(keywords_file) if keywords_file is not None else None
    console = _stdout()
    with _friendly_errors(debug):
        with _status(console, f"Fetching {ticker.upper()} from SEC EDGAR..."):
            result = fetcher.fetch_analysis_inputs(
                ticker,
                form=form,
                include_amendments=include_amendments,
                refresh=refresh,
                transcript_path=transcript,
                cache_dir=cache_dir,
            )
        with _status(console, "Computing metrics and narrative diffs..."):
            bundle = pipeline.assemble_bundle(result, max_diffs=max_diffs, radar=radar)
        artifacts = report_scaffold.write_artifacts(bundle, out_dir, force=force)
        console.print(render_build_summary(bundle, artifacts))
        _print_plain(console, f"Bundle: {artifacts.bundle_path}")
        _print_plain(console, f"Memo: {artifacts.memo_path}")
        _print_plain(console, _next_step(artifacts))


def _next_step(artifacts: ReportArtifacts) -> str:
    """What to do after ``build``: nothing for a complete kept memo, else run the skill."""
    if artifacts.memo_preserved:
        memo_text = artifacts.memo_path.read_text(encoding="utf-8", errors="replace")
        pending = report_scaffold.find_unfilled_placeholders(memo_text)
        if not pending:
            return "Memo already complete; nothing to do."
        return (
            "Next: run the analyze-earnings skill in Claude Code to fill the pending sections "
            f"({', '.join(pending)}) of {artifacts.memo_path.name}."
        )
    return (
        "Next: run the analyze-earnings skill in Claude Code to write the qualitative "
        f"sections of {artifacts.memo_path.name} from {artifacts.bundle_path.name}."
    )


def main() -> None:
    """Console-script entry point."""
    app(prog_name="earnings-analyzer")
