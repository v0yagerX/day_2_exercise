"""Doc regression guards: CLAUDE.md, README.md and the analyze-earnings skill must match the code.

Network-free. The SKILL.md snippets are executed in-process against a realistic bundle from
``tests.bundle_factory`` written by ``report_scaffold.write_artifacts``.
"""

from __future__ import annotations

import ast
import functools
import re
import sys
import types
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import typer
from pydantic import BaseModel
from typer.testing import CliRunner

from earnings_analyzer import cli, fetcher, report_scaffold
from earnings_analyzer.models import (
    CANONICAL_SECTIONS,
    DEFAULT_RADAR_TOPICS,
    METRIC_SPECS,
    QUALITATIVE_SECTIONS,
    AnalysisBundle,
    ChangeType,
    FlagCode,
    ReportArtifacts,
)
from tests.bundle_factory import make_bundle

ROOT = Path(__file__).resolve().parents[1]
CLAUDE_MD = ROOT / "CLAUDE.md"
README_MD = ROOT / "README.md"
SKILL_MD = ROOT / ".claude" / "skills" / "analyze-earnings" / "SKILL.md"
DOCS = (CLAUDE_MD, README_MD, SKILL_MD)
SRC = ROOT / "src" / "earnings_analyzer"
ENV = {"COLUMNS": "200", "NO_COLOR": "1"}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _prose(text: str) -> str:
    """``text`` without fenced code blocks."""
    return re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)


# ---------------------------------------------------------------------------
# Size limits and skill frontmatter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("path", "limit"), [(CLAUDE_MD, 150), (SKILL_MD, 300)])
def test_line_limits(path: Path, limit: int) -> None:
    lines = _text(path).splitlines()
    assert len(lines) < limit, f"{path.name} has {len(lines)} lines (limit: fewer than {limit})"


def _frontmatter(text: str) -> dict[str, str]:
    match = re.match(r"---\n(.*?)\n---\n", text, flags=re.S)
    assert match, "SKILL.md must start with a '---' YAML frontmatter block"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        assert sep and re.fullmatch(r"[a-z][a-z-]*", key), f"bad frontmatter line {line!r}"
        assert key not in fields, f"duplicate frontmatter key {key!r}"
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        else:
            # Plain YAML scalars may not contain ': ' or ' #' and may not start with an indicator.
            assert ": " not in value and " #" not in value, f"{key} must be quoted"
            assert not value or value[0] not in "[]{}&*!|>%@`'\"#", f"{key} must be quoted"
        fields[key] = value
    return fields


def test_skill_frontmatter() -> None:
    fields = _frontmatter(_text(SKILL_MD))
    assert set(fields) == {"name", "description", "argument-hint", "allowed-tools"}
    assert fields["name"] == "analyze-earnings"
    assert SKILL_MD.parent.name == fields["name"]
    description = fields["description"]
    assert 100 <= len(description) <= 1024
    first_word = description.split()[0]
    assert first_word.endswith("s") and first_word[0].isupper(), "third-person verb expected"
    assert not re.search(r"\b(I|you|your|we)\b", description, flags=re.I)
    assert "Use when" in description
    assert fields["argument-hint"] == "<TICKER> [transcript-path]"
    tools = {t.strip() for t in fields["allowed-tools"].split(",")}
    assert {"Bash", "Read", "Edit", "Glob"} <= tools


# ---------------------------------------------------------------------------
# CLI flags, exit codes and output lines
# ---------------------------------------------------------------------------


def _flags(params: Any) -> set[str]:
    return {opt for p in params for opt in (*p.opts, *p.secondary_opts) if opt.startswith("--")}


def _command_options() -> dict[str, set[str]]:
    """``--option`` names per command (``""`` = the root group's options)."""
    group = typer.main.get_command(cli.app)
    options = {"": _flags(group.params)}
    for name, command in group.commands.items():  # type: ignore[attr-defined]
        options[name] = _flags(command.params)
    return options


def test_every_documented_flag_exists() -> None:
    options = _command_options()
    known = set().union(*options.values())
    for path in DOCS:
        flags = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", _text(path)))
        unknown = flags - known
        assert not unknown, f"{path.name} mentions flags the CLI does not have: {sorted(unknown)}"


def _command_usages(text: str) -> Iterator[tuple[str, str]]:
    """``(command, flags text)`` for every ``uv run earnings-analyzer fetch|build`` line plus
    its indented ``[...]`` continuation lines."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = re.search(r"uv run earnings-analyzer (?:\[[^\]]*\] )*(fetch|build)\b(.*)", line)
        if not match:
            continue
        usage = match.group(2)
        for follow in lines[i + 1 :]:
            if not re.match(r"\s+\[", follow):
                break
            usage += " " + follow
        yield match.group(1), usage


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_command_usages_use_that_commands_flags(path: Path) -> None:
    options = _command_options()
    usages = list(_command_usages(_text(path)))
    assert usages, f"{path.name} shows no 'uv run earnings-analyzer' command"
    for command, usage in usages:
        flags = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", usage))
        allowed = options[command] | options[""]
        assert flags <= allowed, f"{path.name}: {command} has no {sorted(flags - allowed)}"


@pytest.mark.parametrize("command", ["fetch", "build"])
def test_full_usage_lists_every_command_flag(command: str) -> None:
    """CLAUDE.md and README.md list every option the command accepts."""
    expected = _command_options()[command] - {"--help"}
    for path in (CLAUDE_MD, README_MD):
        shown = set()
        for name, usage in _command_usages(_text(path)):
            if name == command:
                shown |= set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", usage))
        assert expected <= shown, f"{path.name} {command} usage misses {sorted(expected - shown)}"


@pytest.mark.parametrize("command", ["fetch", "build"])
def test_documented_flags_appear_in_help(command: str) -> None:
    result = CliRunner().invoke(cli.app, [command, "--help"], env=ENV)
    assert result.exit_code == 0
    for flag in _command_options()[command]:
        assert flag in result.output


#: Panel title -> exception that ``cli._friendly_errors`` maps to it.
PANEL_EXCEPTIONS: dict[str, BaseException] = {
    "SEC EDGAR identity required": fetcher.EdgarIdentityError("EDGAR_IDENTITY is not set."),
    "Invalid input": fetcher.InputError('Invalid ticker "AM D".'),
    "Memo was written from a different bundle": report_scaffold.StaleMemoError(
        Path("reports/AMD/2026-11-04_10-Q_memo.md"), ["| Total | 1 | 2 | 3 | 4 |"]
    ),
    "SEC fetch failed": fetcher.FetchError("No 10-Q or 10-K filing on SEC EDGAR for ACME."),
}


def _observed_exit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, title: str) -> int:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise PANEL_EXCEPTIONS[title]

    monkeypatch.setattr(fetcher, "fetch_analysis_inputs", boom)
    result = CliRunner().invoke(cli.app, ["build", "AMD", "--out-dir", str(tmp_path)], env=ENV)
    assert title in result.output
    return result.exit_code


def _skill_exit_table() -> list[tuple[int, str]]:
    table = re.search(r"^\| Exit \| Panel title \|.*?\n\n", _text(SKILL_MD), flags=re.M | re.S)
    assert table, "SKILL.md step 2 needs the '| Exit | Panel title | ...' table"
    rows = re.findall(r"^\| (\d+) \| ([^|]+?) \|", table.group(0), flags=re.M)
    return [(int(code), title) for code, title in rows]


def test_skill_exit_table_matches_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = _skill_exit_table()
    assert {code for code, _ in rows} == {0, 1, 2}
    titles = set()
    for code, cell in rows:
        title = next((t for t in PANEL_EXCEPTIONS if cell.startswith(t)), None)
        if code == 0:
            continue
        assert title is not None, f"SKILL.md exit table row {cell!r} names no CLI panel"
        titles.add(title)
        assert _observed_exit(monkeypatch, tmp_path, title) == code, title
    assert titles == set(PANEL_EXCEPTIONS)


def test_readme_and_claude_exit_codes_match_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    readme_rows = re.findall(r"^\| (\d+) \| (.+) \|$", _text(README_MD), flags=re.M)
    claude = re.search(r"Exit codes: (.*?130 interrupted)", _text(CLAUDE_MD), flags=re.S)
    assert claude, "CLAUDE.md must list the exit codes"
    claude_rows = re.findall(r"(?:^|; )(\d+) (.*?)(?=; \d+ |$)", claude.group(1), flags=re.S)
    for name, rows in (("README.md", readme_rows), ("CLAUDE.md", claude_rows)):
        documented = {
            title: int(code)
            for code, cell in rows
            for title in re.findall(r'"([^"]+)"', cell)
            if title in PANEL_EXCEPTIONS
        }
        assert set(documented) == set(PANEL_EXCEPTIONS), f"{name} misses panel titles"
        for title, code in documented.items():
            assert _observed_exit(monkeypatch, tmp_path, title) == code, f"{name}: {title}"
        assert any(code == "130" for code, _ in rows), f"{name} misses exit code 130"


def test_skill_next_step_lines_match_cli(tmp_path: Path) -> None:
    """The three ``Next:`` variants the skill parses are what ``build`` prints."""
    skill = _text(SKILL_MD)
    for prefix in ("Bundle: ", "Memo: "):
        assert f"`{prefix}reports/<TICKER>/<STEM>_" in skill
        assert f'f"{prefix}{{artifacts.' in _text(SRC / "cli.py")
    bundle = make_bundle()
    fresh = report_scaffold.write_artifacts(bundle, tmp_path)
    memo_text = fresh.memo_path.read_text(encoding="utf-8")
    ids = [section_id for section_id, _ in QUALITATIVE_SECTIONS]
    partial_text = memo_text.replace(
        report_scaffold.placeholder_block(ids[0]), "- Written analysis."
    )
    complete_text = partial_text
    for section_id in ids[1:]:
        complete_text = complete_text.replace(
            report_scaffold.placeholder_block(section_id), "- Written analysis."
        )
    kept = ReportArtifacts(
        bundle_path=fresh.bundle_path, memo_path=fresh.memo_path, memo_preserved=True
    )
    lines = [cli._next_step(fresh)]
    for text in (partial_text, complete_text):
        fresh.memo_path.write_text(text, encoding="utf-8")
        lines.append(cli._next_step(kept))
    documented = re.findall(r"^- `((?:Next: |Memo already)[^`]*)`", skill, flags=re.M)
    assert len(documented) == 3
    for pattern, line in zip(documented, lines, strict=True):
        parts = [re.escape(p) for p in re.split(r"\.\.\.|<[^>]+>", pattern)]
        assert re.fullmatch(".*?".join(parts), line), f"{pattern!r} does not match {line!r}"


# ---------------------------------------------------------------------------
# Bundle field paths and section ids
# ---------------------------------------------------------------------------

_PATH_RE = re.compile(
    r"(?<![\w.\"'])(metadata|financials|filing_diff_yoy|filing_diff|warnings)"
    r"((?:\.[A-Za-z_]\w*|\[[^\]\n]*\])+)"
)
_SEGMENT_RE = re.compile(r"\.([A-Za-z_]\w*)|\[([^\]\n]*)\]")
_LITERAL_KEYS: dict[str, set[str]] = {
    "diff_counts": set(typing.get_args(ChangeType)),
    "topic_counts": set(DEFAULT_RADAR_TOPICS),
    "section_counts": set(CANONICAL_SECTIONS),
}


def _unwrap(annotation: Any) -> Any:
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _unwrap(args[0])
    if typing.get_origin(annotation) is typing.Annotated:
        return _unwrap(typing.get_args(annotation)[0])
    return annotation


def _check_selector(item: Any, selector: str, where: str) -> None:
    field, _, value = selector.partition("=")
    assert isinstance(item, type) and issubclass(item, BaseModel), where
    assert field in item.model_fields, f"{where}: {item.__name__} has no field {field!r}"
    if field == "key":
        assert value in METRIC_SPECS, f"{where}: unknown metric key {value!r}"
    elif field == "code":
        assert value in typing.get_args(FlagCode), f"{where}: unknown flag code {value!r}"


def _resolve(path: str, root: str, rest: str) -> None:
    annotation: Any = AnalysisBundle.model_fields[root].annotation
    owner = root
    for attr, index in _SEGMENT_RE.findall(rest):
        annotation = _unwrap(annotation)
        origin = typing.get_origin(annotation)
        if origin is dict:
            key = attr or index.strip("\"'")
            allowed = _LITERAL_KEYS.get(owner)
            if allowed is not None:
                assert key in allowed, f"{path}: {key!r} is not a key of {owner}"
            owner = key
            annotation = typing.get_args(annotation)[1]
            # Inner dict of section_counts is keyed by change type.
            if owner in _LITERAL_KEYS["section_counts"]:
                owner = "diff_counts"
        elif attr:
            assert isinstance(annotation, type) and issubclass(annotation, BaseModel), path
            assert attr in annotation.model_fields, f"{path}: no field {attr!r}"
            owner = attr
            annotation = annotation.model_fields[attr].annotation
        else:
            assert origin is list, f"{path}: [{index}] used on a non-list"
            item = _unwrap(typing.get_args(annotation)[0])
            if index:
                _check_selector(item, index, path)
            annotation = item


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_bundle_field_paths_exist(path: Path) -> None:
    found = list(_PATH_RE.finditer(_text(path)))
    if path == SKILL_MD:
        assert len(found) >= 15
    for match in found:
        _resolve(match.group(0), match.group(1), match.group(2))


def test_period_table_citations_use_rows() -> None:
    text = _text(SKILL_MD)
    mentions = re.findall(r"financials\.(\w+_period_table)(\.rows\[)?", text)
    assert {name for name, _ in mentions} == {"raw_period_table", "annual_period_table"}
    assert all(rows for _, rows in mentions), "cite period tables as ...period_table.rows[key=...]"


def test_skill_section_table_matches_models() -> None:
    rows = re.findall(r"^\| (\d) \| `([a-z_]+)` \| ([^|]+?) \|", _text(SKILL_MD), flags=re.M)
    assert [(int(n), sid, title) for n, sid, title in rows] == [
        (i, sid, title) for i, (sid, title) in enumerate(QUALITATIVE_SECTIONS, start=1)
    ]


def test_readme_lists_section_titles_in_order() -> None:
    listed = re.findall(r"^  (\d)\. (.+)$", _text(README_MD), flags=re.M)
    assert [(int(n), t) for n, t in listed] == [
        (i, title) for i, (_, title) in enumerate(QUALITATIVE_SECTIONS, start=1)
    ]


def test_ranked_diff_example_reads_at_least_15() -> None:
    text = _text(SKILL_MD)
    assert "at least ranks 1-15" in text
    first = re.search(r'"\$BUNDLE" filing_diff (\d+) (\d+)', text)
    assert first and int(first.group(1)) == 1 and int(first.group(2)) >= 15


def test_readme_delta_units() -> None:
    sentence = re.search(
        r"Percent deltas are relative changes\.(.*?)Missing", _text(README_MD), re.S
    )
    assert sentence
    assert "basis points" in sentence.group(1)
    assert "absolute" in sentence.group(1) and "current ratio" in sentence.group(1)


# ---------------------------------------------------------------------------
# Identifiers and warning codes
# ---------------------------------------------------------------------------


@functools.cache
def _source_identifiers() -> set[str]:
    names: set[str] = set()
    for module in SRC.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.add(node.value)
            elif isinstance(node, ast.FunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
    return names


#: Claude Code Edit-tool parameters named by the skill (not identifiers of this package).
SKILL_TOOL_PARAMETERS = frozenset({"old_string", "new_string"})


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_backticked_identifiers_exist_in_code(path: Path) -> None:
    """Every `snake_case` token in the prose (warning codes, metric keys, fields, helpers)."""
    known = _source_identifiers() | SKILL_TOOL_PARAMETERS
    tokens = set(re.findall(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`", _prose(_text(path))))
    assert tokens
    unknown = sorted(t for t in tokens if t not in known)
    assert not unknown, f"{path.name} names identifiers the code does not have: {unknown}"


@functools.cache
def _warning_severities() -> dict[str, set[str]]:
    """Warning code -> severities passed as literals where the code is emitted."""
    emitters = {"_warning", "add", "_Issue", "_pipeline_warning", "AnalysisWarning"}
    found: dict[str, set[str]] = {}
    for module in SRC.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name not in emitters:
                continue
            kwargs = {kw.arg: kw.value for kw in node.keywords}
            code = kwargs.get("code", node.args[0] if node.args else None)
            severity = kwargs.get("severity", node.args[2] if len(node.args) > 2 else None)
            if not (isinstance(code, ast.Constant) and isinstance(code.value, str)):
                continue
            if severity is None:
                found.setdefault(code.value, set()).add("warning")
            elif isinstance(severity, ast.Constant):
                found.setdefault(code.value, set()).add(severity.value)
            else:
                found.setdefault(code.value, set()).add("<computed>")
    return found


#: Severities the docs state (SKILL.md Gotchas: "(note)" / "... is a note"; README notes list).
DOCUMENTED_INFO = (
    "transcript_not_found",
    "current_filing_is_amendment",
    "sequential_spans_annual_report",
    "concept_filled_from_facts",
    "statements_rebuilt_from_facts",
    "per_share_restated",
    "q4_per_share_derived",
    "period_table_truncated",
    "duplicate_diffs_collapsed",
    "cache_problems",
)
DOCUMENTED_WARNING = (
    "transcript_possibly_stale",
    "transcript_unusable",
    "transcript_truncated",
    "amendment_partial",
    "possible_stock_split",
    "inconsistent_composition",
    "q4_eps_not_derivable",
    "quarterly_annual_mismatch",
    "earnings_release_truncated",
    "earnings_release_exhibit_missing",
    "section_size_mismatch",
    "fiscal_period_label_unverified",
    "fiscal_period_label_inconsistent",
    "fiscal_period_label_missing",
    "statement_columns_stale",
)


@pytest.mark.parametrize(
    ("code", "severity"),
    [(c, "info") for c in DOCUMENTED_INFO] + [(c, "warning") for c in DOCUMENTED_WARNING],
)
def test_documented_warning_severity(code: str, severity: str) -> None:
    assert _warning_severities().get(code) == {severity}, code
    assert any(f"`{code}`" in _text(path) for path in DOCS), f"no doc mentions {code}"


# ---------------------------------------------------------------------------
# SKILL.md snippets run against a realistic bundle
# ---------------------------------------------------------------------------


def _snippets() -> list[tuple[list[str], str]]:
    """``(argv after the bundle path, python code)`` of every ``uv run python -`` snippet."""
    found = []
    for block in re.findall(r"```bash\n(.*?)```", _text(SKILL_MD), flags=re.S):
        match = re.search(
            r'uv run python - "\$BUNDLE"(.*?)<<\'EOF\'\n(.*?)^EOF$', block, re.M | re.S
        )
        if match:
            found.append((re.findall(r'"\$MEMO"|\'[^\']*\'|\S+', match.group(1)), match.group(2)))
    return found


def _run_snippet(
    code: str, argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    monkeypatch.setattr(sys, "argv", ["-", *argv])
    try:
        exec(compile(code, "<SKILL.md snippet>", "exec"), {"__name__": "__main__"})
    except SystemExit as exc:
        assert exc.code in (None, 0), f"snippet exited with {exc.code!r}"
    return capsys.readouterr().out


RELEASE_TEXT = (
    "AMD Reports Third Quarter 2026 Financial Results. Third quarter revenue was $10.85 billion, "
    "gross margin was 54% and diluted earnings per share was $0.88.\n\n"
    + "Segment highlights and product announcements. "
    * 200
    + "\n\nCurrent Outlook\n\nAMD's outlook statements are based on current expectations. For "
    "the fourth quarter of 2026, AMD expects revenue to be approximately $11.6 billion, plus or "
    "minus $300 million, and non-GAAP gross margin to be approximately 54%."
)


@pytest.fixture
def written(tmp_path: Path) -> ReportArtifacts:
    """A realistic 10-Q bundle (with a multi-chunk 8-K release) and its pending memo."""
    bundle = make_bundle()
    diff = bundle.filing_diff.model_copy(update={"earnings_release_8k_text": RELEASE_TEXT})
    bundle = bundle.model_copy(update={"filing_diff": diff})
    return report_scaffold.write_artifacts(bundle, tmp_path)


def _args(raw: list[str], artifacts: ReportArtifacts) -> list[str]:
    out = [str(artifacts.bundle_path)]
    for arg in raw:
        out.append(str(artifacts.memo_path) if arg == '"$MEMO"' else arg.strip("'"))
    return out


def test_skill_has_four_snippets() -> None:
    assert len(_snippets()) == 4


def test_overview_snippet(
    written: ReportArtifacts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, code = _snippets()[0]
    out = _run_snippet(code, _args(raw, written), monkeypatch, capsys)
    for expected in (
        "'earnings_release_exhibit': 'EX-99.1'",
        "== financials.income",
        " | gross_margin | ",
        "section_counts: {'Risk Factors':",
        "== warnings (data gaps: acknowledge)",
        "== notes (benign)",
        "metrics/",
    ):
        assert expected in out
    notes = out.split("== notes (benign)")[1]
    assert "metrics/" in notes  # the factory's METRICS_WARNING is an info note


def test_diff_and_text_snippets(
    written: ReportArtifacts,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (diff_raw, diff_code), (text_raw, text_code) = _snippets()[1:3]
    out = _run_snippet(diff_code, _args(diff_raw, written), monkeypatch, capsys)
    assert "### filing_diff diff #1 |" in out and ("OLD:" in out or "NEW:" in out)
    removed = _run_snippet(
        diff_code, _args(["filing_diff_yoy", "1", "999", "removed"], written), monkeypatch, capsys
    )
    assert "| removed |" in removed and "| added |" not in removed
    chunk = _run_snippet(text_code, _args(["8k", "1"], written), monkeypatch, capsys)
    assert chunk.startswith(f"[filing_diff.earnings_release_8k_text: {len(RELEASE_TEXT)} chars")
    assert "Current Outlook" in chunk
    search = _run_snippet(text_code, _args(text_raw, written), monkeypatch, capsys)
    assert "--- match at char" in search and "AMD expects revenue" in search
    bare = report_scaffold.write_artifacts(make_bundle(with_transcript=False), tmp_path / "bare")
    with pytest.raises(AssertionError, match="transcript_text is null"):
        _run_snippet(text_code, _args(["transcript", "0"], bare), monkeypatch, capsys)


def test_verify_snippet(
    written: ReportArtifacts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, code = _snippets()[3]
    args = _args(raw, written)
    out = _run_snippet(code, args, monkeypatch, capsys)
    assert "pending ids: ['executive_verdict'," in out and "markers left: 12" in out
    assert "GENERATED TEXT CHANGED" not in out

    memo = written.memo_path.read_text(encoding="utf-8")
    bundle = AnalysisBundle.model_validate_json(written.bundle_path.read_text(encoding="utf-8"))
    margin = bundle.financials.metric("gross_margin")
    assert margin is not None
    cited = report_scaffold.format_value(margin.current, margin.unit)
    for section_id, _ in QUALITATIVE_SECTIONS:
        memo = memo.replace(
            report_scaffold.placeholder_block(section_id),
            f"- Gross margin {cited} (bundle: financials.income[key=gross_margin].current); "
            "an invented 61.2% figure.",
        )
    written.memo_path.write_text(memo, encoding="utf-8")
    out = _run_snippet(code, args, monkeypatch, capsys)
    assert "pending ids: [] | markers left: 0" in out
    assert "GENERATED TEXT CHANGED" not in out
    assert "NOT FOUND verbatim in bundle/memo tables: 61.2%" in out
    assert f"NOT FOUND verbatim in bundle/memo tables: {cited}" not in out

    tampered = memo.replace("## Key Metrics", "## Key metrics (edited)")
    written.memo_path.write_text(tampered, encoding="utf-8")
    out = _run_snippet(code, args, monkeypatch, capsys)
    assert "GENERATED TEXT CHANGED: ## Key Metrics" in out


def test_unverified_fiscal_period_wording_matches_memo() -> None:
    """SKILL.md step 4 / step 7 quote the memo header the scaffold writes for an unverified
    fiscal period (label ``None``, metrics on a fallback statement column)."""
    bundle = make_bundle()
    current = bundle.metadata.current_filing.model_copy(update={"fiscal_period_label": None})
    metadata = bundle.metadata.model_copy(update={"current_filing": current})
    memo = report_scaffold.render_memo(bundle.model_copy(update={"metadata": metadata}))
    assert "**Fiscal period:** unverified (period ended " in memo
    assert "**Caution:** " in memo
    skill = _text(SKILL_MD)
    assert "`**Fiscal period:** unverified (...)`" in skill
    assert "`**Caution:**`" in skill
    assert "write `unverified (period ended <date>)`" in skill
