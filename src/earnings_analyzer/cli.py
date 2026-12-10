"""Typer CLI exposed as ``earnings-analyzer`` (Workstream D).

Commands::

    earnings-analyzer fetch TICKER [--form 10-Q|10-K|auto] [--refresh] [--include-amendments]
    earnings-analyzer build TICKER [--transcript PATH] [--out-dir reports] [--form ...]
                                   [--refresh] [--include-amendments] [--max-diffs N]
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="earnings-analyzer",
    help="Automated Earnings & SEC Filing Diff Analyzer.",
    no_args_is_help=True,
)


def main() -> None:
    """Console-script entry point."""
    app()
