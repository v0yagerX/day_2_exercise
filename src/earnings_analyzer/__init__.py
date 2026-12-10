"""Automated Earnings & SEC Filing Diff Analyzer.

Python does every SEC fetch, XBRL parse, metric and text diff deterministically; Claude only
reads the generated ``bundle.json`` for qualitative synthesis.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("earnings-analyzer")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0"

__all__ = ["__version__"]
