"""Narrative section diff & risk radar (Workstream C).

Extracts comparable narrative sections from edgartools filing objects, normalizes away
formatting noise, aligns paragraphs between the prior and current filing, classifies each
change as added / removed / modified, tags high-signal investor topics, and ranks + caps the
result by materiality so the bundle stays small and high-signal.

Everything here is deterministic: the same two texts always produce the same diffs, scores
and ordering. Numbers inside paragraphs are never interpreted (metric math lives in
``metrics``); tables and numeric blocks are filtered out before diffing.

Pipeline for one section pair::

    raw text --normalize_text--> clean text --split_paragraphs--> paragraphs (boilerplate out)
    old/new paragraphs --align (exact, split/merge, fuzzy)--> added / removed / modified
    each diff --tag_topics + materiality--> ParagraphDiff ; all sections --rank_and_cap--> top N

Trivial vs. material edits
--------------------------
A paired paragraph whose similarity exceeds ``MODIFIED_MAX_SIMILARITY`` (0.92) is a
*trivial* edit and is not reported: a typo, plural, punctuation or formatting change, a
synonym swap within one modal class ("may" -> "could"), or a date / period roll-over (full
dates and period lengths are masked before comparison). Similarity is diluted by paragraph
length, so a high score alone does not make an edit trivial. A pair above the threshold is
kept as ``modified`` when any changed span (``difflib`` opcodes over the word tokens) is a
*material small edit*:

* a negation flip ("will be sufficient" -> "will not be sufficient", "was effective" ->
  "was not effective");
* a modality flip between hypothetical (may/might/could/would/should/can), firm
  (will/shall/must) and realized (has/have/had) wording, e.g. a risk that "could increase"
  costs now "has and may continue to increase" them;
* a direction flip ("expect gross margin to increase" -> "decrease") or an intensity
  change ("adversely" -> "materially adversely");
* a clause or sentence of >= 6 content words added, removed or rewritten;
* a radar topic that appears in, or disappears from, the changed sentences (a new subpoena
  sentence);
* a changed figure inside a sentence tagged ``guidance`` / ``outlook``.

For such a kept pair, ``old_text`` / ``new_text`` hold only the changed sentences (with
one neighbouring sentence of context; " ... " joins non-adjacent groups) and
``similarity_score`` is measured on those sentences, so a sentence appended to a very long
paragraph is never clipped away.
"""

from __future__ import annotations

import difflib
import html
import itertools
import json
import logging
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from earnings_analyzer.models import (
    CANONICAL_SECTIONS,
    SECTION_MDNA,
    SECTION_RISK_FACTORS,
    AnalysisWarning,
    ChangeType,
    ComparisonBasis,
    FilingDiffResult,
    FilingSections,
    ParagraphDiff,
    WarningSeverity,
)

logger = logging.getLogger(__name__)

#: Similarity band for ``modified``: below 0.35 the pair is treated as removed + added,
#: above 0.92 the change is trivial (typo/date/formatting-only) and is ignored unless it is
#: a material small edit (see the module docstring).
MODIFIED_MIN_SIMILARITY = 0.35
MODIFIED_MAX_SIMILARITY = 0.92
DEFAULT_MAX_DIFFS = 40

#: ``build_filing_diff``: share of the cap reserved, split evenly, for the compared
#: sections (each section gets ``int(max_diffs * SHARE / n_sections)`` guaranteed slots, in
#: its own rank order) so one noisy section cannot crowd every other section out.
SECTION_FLOOR_SHARE = 0.5
#: Materiality multiplier for added/removed diffs of a section whose paragraph count changed
#: 10x or more (``section_size_mismatch``: usually a format change, not new language).
SIZE_MISMATCH_FACTOR = 0.25

#: ``old_text``/``new_text`` longer than this are clipped at a word boundary (``truncated``).
MAX_PARAGRAPH_CHARS = 1800
_ELLIPSIS = " ..."

#: Radar type: topic name (from ``models.DEFAULT_RADAR_TOPICS``) -> regex patterns.
Radar = Mapping[str, Sequence[str]]

_WARNING_SOURCE = "diff_engine"

# ---------------------------------------------------------------------------
# Default radar
# ---------------------------------------------------------------------------
# Patterns are compiled with ``re.IGNORECASE``; ``(?-i:...)`` marks the case-sensitive parts
# (acronyms such as AI / RPO must be upper-case whole words, so "said"/"maintain" never match).

DEFAULT_RADAR: Radar = MappingProxyType(
    {
        "guidance": (
            r"(?<!accounting )(?<!authoritative )\bguidance\b",
            # company guidance stated without the word: "Management expects net interest
            # income to be approximately $106.2 billion", "we expect capex of about $2 billion"
            r"\b(?:management|we|the (?:company|firm))\s+(?:now\s+)?"
            r"(?:expects?|anticipates?|projects?)\b[^.]{0,120}?\b(?:to be|of)\s+"
            r"(?:approximately|about|between|in the range of|at least)\b",
            r"\b(?:full[- ]year|fourth[- ]quarter|next[- ]quarter)\s+(?:outlook|guidance)\b",
        ),
        "outlook": (r"\boutlooks?\b",),
        "tariff": (
            r"\btariffs?\b",
            r"\b(?:import|export|customs) duties\b",
            r"\btrade wars?\b",
        ),
        "macro": (
            r"\bmacro\b",
            r"\bmacro-?economic\b",
            r"\brecession(?:s|ary)?\b",
            r"\binflation(?:ary)?\b",
        ),
        "margin": (r"\bmargins?\b",),
        "pricing": (
            r"\bpricing\b",
            r"\bprice (?:increases?|reductions?|cuts?|declines?|decreases?|erosion|pressures?)\b",
            r"\baverage selling prices?\b",
            r"(?-i:\bASPs?\b)",
        ),
        "competition": (
            r"\bcompetition\b",
            r"\bcompetitive\b",
            r"\bcompetitors?\b",
        ),
        "customer concentration": (
            r"\bcustomer concentration\b",
            # not a geographic list ("a concentration of customers, operations, employees")
            r"\bconcentration of (?:\w+ ){0,3}customers?\b"
            r"(?!,\s*(?:operations|employees|suppliers|facilities|manufacturing))",
            r"\bsignificant customers?\b(?=[^.]{0,120}\b(?:revenue|net sales|sales)\b)",
            r"\b(?:one|a small number of|a limited number of|a few|few|two|three) "
            r"(?:\w+ ){0,2}customers? (?:\w+ ){0,2}accounted for\b",
            r"\bcustomers? accounted for (?:approximately |about |over |more than )?\d",
            r"\b(?:small|limited) number of (?:\w+ ){0,3}customers\b",
            r"\bcustomers? (?:\w+ ){0,3}(?:account|accounts|accounted|represent|represents|"
            r"represented)\b[^.]{0,40}\b(?:for|of)\b[^.]{0,60}\b(?:revenue|net sales|sales)\b",
            r"\b(?:revenue|sales) (?:is|are|was|were|remains?) concentrated\b",
            r"\b(?:largest|top (?:five|ten|\d+)|single|one|two|three|four) "
            r"(?:direct |indirect |end )?customers?\b[^.]{0,80}\b(?:revenue|net sales)\b",
        ),
        "backlog": (r"\bbacklogs?\b",),
        "RPO": (
            r"(?-i:\bRPOs?\b)",
            r"\bremaining performance obligations?\b",
        ),
        "restructuring": (
            r"\brestructur(?:e|es|ed|ing)\b",
            r"\bworkforce reductions?\b",
            r"\breductions? in force\b",
            r"\blayoffs?\b",
        ),
        "impairment": (r"\bimpair(?:ment|ments|ed)\b",),
        "goodwill": (r"\bgoodwill\b",),
        "liquidity": (r"\bliquidity\b",),
        "covenant": (r"\bcovenants?\b",),
        "litigation": (
            r"\blitigations?\b",
            r"\blawsuits?\b",
            r"\blegal proceedings?\b",
            r"\bclass actions?\b",
        ),
        "investigation": (
            r"\binvestigations?\b",
            r"\bsubpoenas?\b",
        ),
        "material weakness": (r"\bmaterial weakness(?:es)?\b",),
        "going concern": (r"\bgoing concern\b",),
        "AI": (
            r"(?-i:\bAI\b)",
            r"(?-i:\bGenAI\b)",
            r"\bartificial intelligence\b",
            r"\bgenerative AI\b",
            r"\bmachine learning\b",
        ),
        "capex": (
            r"\bcapital expenditures?\b",
            r"\bcapex\b",
            r"\bcapital spending\b",
        ),
    }
)

#: Sentence-level exclusions for the *default* radar only (custom radars are never
#: filtered): a topic hit counts only when the sentence containing it matches none of the
#: topic's exclusions. "guidance" in accounting-standard, tax and regulatory text and
#: "outlook" in macroeconomic (CECL) or credit-rating text are not company guidance.
DEFAULT_RADAR_EXCLUSIONS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "guidance": (
            r"(?-i:\bASUs?\b)|\baccounting standards? updates?\b",
            r"\baccounting (?:standards?|pronouncements?)\b",
            r"\b(?:prospective|retrospective)(?:ly)?\b[^.]{0,60}\b(?:basis|transition)\b",
            r"\btransition (?:basis|method|approach)\b",
            r"\badopt(?:s|ed|ion|ing)?\b|\bamend(?:s|ed|ments?)?\b|\beffective date\b",
            r"(?-i:\b(?:OECD|IRS|GDPR|FASB|SEC)\b)|\bPillar Two\b",
            r"\btax (?:authorities|rules|laws?|treatment|purposes|regulations)\b",
            r"\bregulat(?:ory|ions?|ors?)\b|\binterpretations? and guidance\b",
            r"\b(?:laws?|rules|legal frameworks?|frameworks?) and guidance\b",
            r"\b(?:administrative|accounting|authoritative|interpretive|supervisory|"
            r"government|governmental|agency) guidance\b",
            r"\baccounting acquirer\b",
            r"\b(?:new|this|such|that|related|additional|further|final|applicable) guidance\b",
            r"\bguidance (?:issued|published|released|provided) by\b",
            r"\bguidance (?:may|will|could|would) be issued\b",
        ),
        "outlook": (
            r"\bmacro-?economic outlooks?\b",
            r"\beconomic outlooks?\b",
            r"\b(?:Moody's|S&P|Standard & Poor's|Fitch)\b",
            r"\b(?:credit )?ratings? (?:and |or )?outlooks?\b",
            r"\bcredit ratings?\b",
            r"\"?\b(?:stable|positive|negative|developing)\"? outlooks?\b",
        ),
    }
)

# ---------------------------------------------------------------------------
# Materiality weights (see ``materiality_score``)
# ---------------------------------------------------------------------------

CHANGE_TYPE_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {"added": 1.0, "removed": 1.0, "modified": 0.9}
)
SECTION_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {SECTION_RISK_FACTORS: 1.2, SECTION_MDNA: 1.0}
)
DEFAULT_SECTION_WEIGHT = 1.0
TOPIC_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "going concern": 2.0,
        "material weakness": 2.0,
        "investigation": 1.25,
        "covenant": 1.25,
        "impairment": 1.0,
        "restructuring": 1.0,
        "litigation": 1.0,
        "guidance": 1.0,
        "outlook": 1.0,
    }
)
DEFAULT_TOPIC_WEIGHT = 0.5
TOPIC_BONUS_CAP = 3.0
LENGTH_FACTOR_MIN = 0.6
LENGTH_FACTOR_FULL_WORDS = 150
#: Every non-trivial modification keeps at least this share of the full magnitude.
MODIFIED_MAGNITUDE_FLOOR = 0.25
#: Multiplier for ``modified`` pairs whose changed tokens are all numbers (numbers are
#: Python's job); scaled linearly by the numeric share of the changed tokens.
NUMERIC_ONLY_FACTOR = 0.3
#: Radar topics marking forward-looking company statements (see ``materiality_score``).
FORWARD_LOOKING_TOPICS: frozenset[str] = frozenset({"guidance", "outlook"})

_CHANGE_TYPES: tuple[ChangeType, ...] = ("added", "removed", "modified")
_CHANGE_TYPE_ORDER: dict[str, int] = {change: i for i, change in enumerate(_CHANGE_TYPES)}

# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ItemSpec:
    part: str  # "I" / "II"
    item: str  # "1A", "2", "7"
    partless_ok: bool  # whether a section without part info may be accepted
    property_name: str | None  # TenK convenience property


#: Heading words that identify the expected item vs. other items (detector mix-ups).
_EXPECTED_TITLE_RES: dict[str, re.Pattern[str]] = {
    SECTION_RISK_FACTORS: re.compile(r"risk\s+factors", re.IGNORECASE),
    SECTION_MDNA: re.compile(r"management|discussion\s+and\s+analysis|md&a", re.IGNORECASE),
}
_OTHER_ITEM_TITLE_RE = re.compile(
    r"unregistered\s+sales|legal\s+proceedings|quantitative\s+and\s+qualitative|"
    r"controls\s+and\s+procedures|financial\s+statements\s+and\s+supplementary|"
    r"^\W*(?:part\s+[ivx]+\W+)?item\s*\d{1,2}[a-z]?\W+financial\s+statements|"
    r"mine\s+safety|defaults\s+upon|other\s+information|exhibits|properties|"
    r"unresolved\s+staff|cybersecurity|market\s+for\s+(?:the\s+)?registrant",
    re.IGNORECASE,
)

_TENK_ITEMS: dict[str, _ItemSpec] = {
    SECTION_RISK_FACTORS: _ItemSpec("I", "1A", True, "risk_factors"),
    SECTION_MDNA: _ItemSpec("II", "7", True, "management_discussion"),
}
# 10-Q "Item 2" exists in both parts (MD&A / unregistered sales), so a part-less match is
# never accepted for MD&A; "Item 1A" only exists in Part II.
_TENQ_ITEMS: dict[str, _ItemSpec] = {
    SECTION_RISK_FACTORS: _ItemSpec("II", "1A", True, None),
    SECTION_MDNA: _ItemSpec("I", "2", False, None),
}

_ITEM_HEADING_RE = re.compile(
    r"^\s*(?:part\s+[ivx]+\s*[,.:-]?\s*)?item\s*(\d{1,2}[a-z]?)\b", re.IGNORECASE
)


def _base_form(form: str) -> str | None:
    """``"10-K/A" -> "10-K"``, ``"10-Q" -> "10-Q"``; ``None`` for other forms."""
    f = form.strip().upper().replace(" ", "")
    if f.endswith("/A"):
        f = f[:-2]
    if f in {"10-K", "10-KT", "10-K405"}:
        return "10-K"
    if f in {"10-Q", "10-QT"}:
        return "10-Q"
    return None


def extract_sections(report: Any, form: str) -> dict[str, str]:
    """Raw text of the canonical sections from an edgartools ``TenK``/``TenQ`` object.

    10-K: Item 1A -> ``SECTION_RISK_FACTORS``, Item 7 -> ``SECTION_MDNA``.
    10-Q: Part II Item 1A -> ``SECTION_RISK_FACTORS``, Part I Item 2 -> ``SECTION_MDNA``.
    Amendments (``10-K/A``, ``10-Q/A``) map like their base form. Sections that cannot be
    found are omitted (never empty strings).

    Accessor cascade (first plausible, non-empty plain-text result wins; every edgartools
    exception is caught and logged, a missing item never raises):

    * 10-Q: ``report.get_item_with_part("Part II", "Item 1A")`` -> ``report.get("Part II,
      Item 1A")`` -> scan ``report.sections`` by ``(part, item)``. Never the bare ``"Item 1A"``
      / ``"Item 2"`` lookups, which are ambiguous between Part I and Part II.
    * 10-K: ``report.get("Item 1A")`` -> ``report.risk_factors`` /
      ``report.management_discussion`` -> scan ``report.sections``.

    A candidate is rejected when it has no prose (heading / table-of-contents fragment) or
    when it starts with a heading for a different item (detector bleed into the next item).

    Raises ``ValueError`` only for forms other than 10-K/10-Q (and their amendments).
    """
    base = _base_form(form)
    if base is None:
        raise ValueError(f"extract_sections supports 10-K/10-Q (and /A amendments), got {form!r}")
    specs = _TENK_ITEMS if base == "10-K" else _TENQ_ITEMS
    sections: dict[str, str] = {}
    for name, spec in specs.items():
        text = _extract_item(report, base, name, spec)
        if text is not None:
            sections[name] = text
        else:
            logger.info("section %r (Part %s Item %s) not found", name, spec.part, spec.item)
    return sections


def _extract_item(report: Any, base: str, name: str, spec: _ItemSpec) -> str | None:
    candidates: list[tuple[str, Callable[[], Any]]] = []
    if base == "10-Q":
        candidates.append(
            (
                "get_item_with_part",
                lambda: report.get_item_with_part(f"Part {spec.part}", f"Item {spec.item}"),
            )
        )
        candidates.append(("get", lambda: report.get(f"Part {spec.part}, Item {spec.item}")))
    else:
        candidates.append(("get", lambda: report.get(f"Item {spec.item}")))
        if spec.property_name:
            prop = spec.property_name
            candidates.append((prop, lambda: getattr(report, prop)))
    candidates.append(("sections", lambda: _scan_sections(report, spec)))

    for label, fetch in candidates:
        try:
            value = fetch()
        except Exception as exc:  # edgartools raises many types; a miss must not raise
            logger.debug("%s via %s failed: %s: %s", name, label, type(exc).__name__, exc)
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        problem = _implausible_item_text(value, spec.item, name)
        if problem:
            logger.warning("rejected %s text from %s: %s", name, label, problem)
            continue
        logger.debug("%s extracted via %s (%d chars)", name, label, len(value))
        return value
    return None


def _scan_sections(report: Any, spec: _ItemSpec) -> str | None:
    """Duck-typed scan of ``report.sections`` (edgartools ``Sections`` dict) by part/item."""
    sections = getattr(report, "sections", None)
    if not sections:
        return None
    values = sections.values() if hasattr(sections, "values") else sections
    fallback: Any = None
    for section in values:
        item = str(getattr(section, "item", "") or "").strip().upper()
        part = str(getattr(section, "part", "") or "").strip().upper()
        if item != spec.item:
            continue
        if part == spec.part:
            return _section_text(section)
        if not part and spec.partless_ok and fallback is None:
            fallback = section
    return _section_text(fallback) if fallback is not None else None


def _section_text(section: Any) -> str | None:
    for method in ("text", "markdown"):  # plain text preferred
        fn = getattr(section, method, None)
        if not callable(fn):
            continue
        try:
            value = fn()
        except Exception as exc:
            logger.debug("section.%s() failed: %s: %s", method, type(exc).__name__, exc)
            continue
        if isinstance(value, str) and value.strip():
            return value
    return None


def _implausible_item_text(text: str, item: str, name: str) -> str | None:
    """Why ``text`` is not plausibly the body of ``item`` (``None`` when it looks fine)."""
    head = text.lstrip()[:300]
    m = _ITEM_HEADING_RE.match(head)
    if m and m.group(1).upper() != item.upper():
        return f"starts with a heading for Item {m.group(1).upper()}"
    if m:
        heading = " ".join(head[m.end() :].split("\n\n")[0].split())[:150]
        expected = _EXPECTED_TITLE_RES[name]
        if not expected.search(heading) and _OTHER_ITEM_TITLE_RE.search(heading):
            return f"heading {heading[:80]!r} belongs to another item"
    body = normalize_text(text[:60_000])
    lines = [ln for ln in body.split("\n") if ln.strip() and not _ITEM_HEADING_RE.match(ln)]
    words = sum(len(_ALPHA_WORD_RE.findall(ln)) for ln in lines)
    if words < 5:
        return "no prose (heading or table-of-contents fragment only)"
    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_SYMBOLS_RE = re.compile("[\u2122\u00ae\u00a9\u2120]")  # TM (R) (C) SM: NFKC would spell them out
_INVISIBLE_RE = re.compile("[\u00ad\u200b-\u200f\u2060\ufeff]")
_PUA_RE = re.compile("[\ue000-\uf8ff]")  # Wingdings bullets etc.
_ENTITY_RE = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s[^<>]*)?/?>")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_BLOCK_TAG_RE = re.compile(
    r"</?(?:p|div|br|tr|li|ul|ol|table|h[1-6]|section|article|blockquote)\b[^>]*>",
    re.IGNORECASE,
)
_HTML_CELL_TAG_RE = re.compile(r"</?t[dh]\b[^>]*>", re.IGNORECASE)

_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": " - ",
        "\u2015": " - ",
        "\u2212": "-",
        "\u2043": "-",
        "\u00a0": " ",
        "\u2007": " ",
        "\u202f": " ",
        "\t": "  ",
        "\f": " ",
        "\v": " ",
        "\r": "",
        "\u2028": "\n",
        "\u2029": "\n\n",
    }
)
_BULLET_GLYPHS = (
    "\u2022\u25cf\u25aa\u25e6\u2023\u2219\u00b7\u25cb\u25a0\u25a1\u25c6\u25c7"
    "\u25ba\u25b8\u27a2\u27a4\u2713\u2714\u2043"
)
_BULLET_RE = re.compile(rf"^(?:[{_BULLET_GLYPHS}\ue000-\uf8ff]+\s*|[-*+]\s+)")
_SPACES_RE = re.compile(r"[ ]{2,}")

_MD_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_TRAILING_HASHES_RE = re.compile(r"\s+#+$")
_MD_BLOCKQUOTE_RE = re.compile(r"^(?:>\s?)+")
_MD_RULE_RE = re.compile(r"^(?:[-*_=]\s*){3,}$")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^()\s]+|<[^>]*>)(?:\s+\"[^\"]*\")?\)")
_MD_BOLD_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_MD_ITALIC_RE = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")
_MD_CODE_RE = re.compile(r"`+([^`]*)`+")
_MD_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!$|>~])")

_PAGE_FURNITURE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?", re.IGNORECASE),
    re.compile(r"-\s*\d{1,4}\s*-"),
    re.compile(r"[A-Z]-\d{1,3}"),
    re.compile(r"(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"),  # roman page numbers
    re.compile(r"\d{1,4}\s*\|\s*[^|]{1,100}(?:\|[^|]{0,60})?"),  # "12 | AMD 2026 Form 10-Q"
    re.compile(r"[^|]{1,100}\|(?:[^|]{1,60}\|)?\s*(?:page\s+)?\d{1,4}", re.IGNORECASE),
)
_TOC_RE = re.compile(
    r"\[?\s*(?:back to\s+|return to\s+)?(?:the\s+)?(?:table of contents|contents|index)\s*\]?"
    r"(?:\([^)]*\))?\.?",
    re.IGNORECASE,
)
_FORM_HEADER_RE = re.compile(
    r"\b(?:form\s+10-[kq]|annual report|quarterly report)\b", re.IGNORECASE
)
_TERMINAL_RE = re.compile(r"[.!?:;][\"')\]]*$")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_COLUMN_GAP_RE = re.compile(r"\S {2,}(?=\S)")
_LIST_ITEM_END_RE = re.compile(r"[;,]\s*(?:and|or)$")


@dataclass(frozen=True)
class _Line:
    text: str
    tabular: bool  # had >= 2 column gaps (runs of 2+ spaces) and no terminal punctuation
    label_row: bool = False  # tabular row whose cells are all short labels (a table header)


#: Marker for lines removed without breaking the block (markdown table separator rows).
_DROP = _Line("", True)
_CELL_SPLIT_RE = re.compile(r"\s{2,}")
_LABEL_CELL_MAX_WORDS = 6


def _is_label_row(cells: Sequence[str]) -> bool:
    """Every cell is a short, unpunctuated label ("Secured by real estate", "Total")."""
    cells = [c for c in cells if c]
    return len(cells) >= 2 and all(
        len(c.split()) <= _LABEL_CELL_MAX_WORDS and not _TERMINAL_RE.search(c) for c in cells
    )


def _clean_line(raw: str) -> _Line | None:
    """Clean one line: ``None`` for removed page furniture (a block break), empty text for a
    blank line, ``_DROP`` for a line removed in place."""
    stripped = raw.strip()
    tabular = len(_COLUMN_GAP_RE.findall(stripped)) >= 2 and not _TERMINAL_RE.search(stripped)
    label_row = tabular and _is_label_row(_CELL_SPLIT_RE.split(stripped))
    line = _SPACES_RE.sub(" ", stripped)
    if not line:
        return _Line("", False)
    if line.startswith("|") and line.count("|") >= 2:
        if _MD_TABLE_SEP_RE.match(line):
            return _DROP  # separator rows carry no content
        cells = [c.strip() for c in line.strip("|").split("|")]
        line = " ".join(c for c in cells if c)
        tabular = True
        label_row = _is_label_row(cells)
        if not line:
            return _Line("", False)
    elif _MD_TABLE_SEP_RE.match(line) and "|" in line:
        return _DROP
    if _MD_RULE_RE.match(line):
        return _Line("", False)
    line = _MD_HEADING_RE.sub("", line)
    line = _MD_TRAILING_HASHES_RE.sub("", line)
    line = _MD_BLOCKQUOTE_RE.sub("", line)
    line = _MD_IMAGE_RE.sub("", line)
    line = _MD_LINK_RE.sub(r"\1", line)
    line = _MD_BOLD_RE.sub(r"\2", line)
    line = _MD_ITALIC_RE.sub(r"\1", line)
    line = line.replace("**", "").replace("__", "")
    line = _MD_CODE_RE.sub(r"\1", line)
    line = _MD_ESCAPE_RE.sub(r"\1", line)
    line = _SPACES_RE.sub(" ", line).strip()
    if not line:
        return _Line("", False)
    if _is_page_furniture(line) or _TOC_RE.fullmatch(line):
        return None
    bullet = _BULLET_RE.match(line)
    if bullet:
        rest = line[bullet.end() :].strip()
        line = f"- {rest}" if rest else ""
    return _Line(_PUA_RE.sub("", line).strip(), tabular, label_row)


def _is_page_furniture(line: str) -> bool:
    if len(line) > 140:
        return False
    if any(rx.fullmatch(line) for rx in _PAGE_FURNITURE_RES[:4]):
        return True
    if "|" in line and len(line.split()) <= 16:
        return any(rx.fullmatch(line) for rx in _PAGE_FURNITURE_RES[4:])
    return False


def _is_header_candidate(line: str) -> bool:
    words = line.split()
    return (
        0 < len(words) <= 12
        and not _TERMINAL_RE.search(line)
        and not line.startswith("- ")
        and sum(ch.isalpha() for ch in line) >= 3
    )


def _is_numeric_token(token: str) -> bool:
    return any(c.isdigit() for c in token) or not any(c.isalnum() for c in token)


def _looks_numeric(text: str) -> bool:
    tokens = text.split()
    if not tokens:
        return False
    return sum(1 for t in tokens if _is_numeric_token(t)) / len(tokens) > 0.4


def _ends_with_number(text: str) -> bool:
    """A table row: unpunctuated line whose last cell is a figure ("Total $ 1,234")."""
    tokens = text.split()
    return bool(tokens) and not _TERMINAL_RE.search(text) and _is_numeric_token(tokens[-1])


def _is_figure_row(text: str) -> bool:
    """Unpunctuated row that starts or ends with a figure (table / chart rows)."""
    tokens = text.split()
    if not tokens or _TERMINAL_RE.search(text):
        return False
    return _is_numeric_token(tokens[-1]) or _is_numeric_token(tokens[0])


#: A sentence cannot end on these words: "an impairment charge of | 40 | $960 million".
_DANGLING_WORDS = frozenset(
    {
        "of", "to", "the", "a", "an", "and", "or", "in", "for", "by", "than", "with", "from",
        "on", "at", "as", "were", "was", "our", "vice",
    }
)  # fmt: skip


def _joins_across_break(prev: _Line, nxt: _Line) -> bool:
    """A sentence broken by a page break: ``prev`` is unfinished prose, ``nxt`` continues.

    ``prev`` must be >= 6 words of non-tabular prose without terminal punctuation (and not a
    list item ending in "; and"). The continuation either starts lower-case, or - when it is
    not a bullet item or a numeric row - starts with a figure / ``$`` / ``(`` / quote, or
    follows a ``prev`` ending in a comma or a word no sentence ends on ("of", "the", "Vice").
    A capitalized line after a complete-looking ``prev`` stays separate (headings).
    """
    if prev.tabular or nxt.tabular or not nxt.text:
        return False
    text = prev.text
    if _TERMINAL_RE.search(text) or _LIST_ITEM_END_RE.search(text):
        return False
    if len(_ALPHA_WORD_RE.findall(text)) < 6 or _looks_numeric(text):
        return False
    first = nxt.text[0]
    if first.islower():
        return True
    if nxt.text.startswith("- ") or _looks_numeric(nxt.text):
        return False
    if first.isdigit() or first in "$(\"'":
        return True
    return text.endswith(",") or text.split()[-1].casefold() in _DANGLING_WORDS


def _normalize_blocks(text: str) -> list[list[_Line]]:
    """Blocks (paragraph candidates) of cleaned lines; see ``normalize_text``."""
    if not text:
        return []
    text = _SYMBOLS_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    if "&" in text:
        text = _ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), text)
    if "<" in text and _HTML_TAG_RE.search(text):
        text = _HTML_COMMENT_RE.sub(" ", text)
        text = _HTML_BLOCK_TAG_RE.sub("\n\n", text)
        text = _HTML_CELL_TAG_RE.sub("  ", text)
        text = _HTML_TAG_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_CHAR_MAP)
    text = _SYMBOLS_RE.sub("", text)

    cleaned = [_clean_line(raw) for raw in text.split("\n")]

    # Running headers/footers: short unpunctuated lines repeated across pages.
    counts: dict[str, int] = defaultdict(int)
    for line in cleaned:
        if line is not None and line.text and _is_header_candidate(line.text):
            counts[line.text] += 1
    repeated = {
        line
        for line, n in counts.items()
        if n >= 3 or (n >= 2 and _FORM_HEADER_RE.search(line) and len(line.split()) <= 10)
    }

    blocks: list[list[_Line]] = []
    current: list[_Line] = []
    for line in cleaned:
        if line is _DROP:
            continue
        if line is None or not line.text or line.text in repeated:
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)

    merged: list[list[_Line]] = []
    for block in blocks:
        if merged and _joins_across_break(merged[-1][-1], block[0]):
            prev = merged[-1]
            prev[-1] = _Line(f"{prev[-1].text} {block[0].text}", False)
            prev.extend(block[1:])
        else:
            merged.append(list(block))
    return merged


def normalize_text(text: str) -> str:
    """Strip HTML/markdown artifacts, page numbers, 'Table of Contents' lines, and collapse
    whitespace while preserving paragraph breaks.

    Steps: unicode NFKC (after dropping TM/(R)/(C) symbols and zero-width characters);
    smart quotes -> ASCII quotes, dashes -> ``-``, non-breaking spaces -> space; HTML tags
    and entities; markdown headings/emphasis/links/escapes/table pipes; page-number lines
    (``12``, ``Page 12``, ``- 12 -``, ``12 | AMD 2026 Form 10-Q``), table-of-contents lines
    and repeated running headers (short unpunctuated lines seen >= 3 times, or >= 2 times
    when they name the form/report). Bullet glyphs become ``"- "``. Runs of spaces collapse
    to one; single line breaks are kept (``split_paragraphs`` decides whether they are soft
    wraps or rows); blank lines separate paragraphs (at most one blank line). Sentences
    broken across a page break are re-joined. Idempotent.
    """
    blocks = _normalize_blocks(text)
    return "\n\n".join("\n".join(line.text for line in block) for block in blocks).strip()


# ---------------------------------------------------------------------------
# Paragraph segmentation & boilerplate filter
# ---------------------------------------------------------------------------

_STARTS_LIST_ITEM_RE = re.compile(r"^(?:- |\(?[a-z0-9]{1,3}\)\s|\d{1,2}\.\s)", re.IGNORECASE)
_XREF_START_RE = re.compile(
    r"^\(?\s*(?:see|refer to|reference is made to|as (?:discussed|described|disclosed) in|"
    r"for (?:a |an |additional |further |more )?(?:discussion|information|details|description)|"
    r"information (?:about|regarding|concerning|on|related to)|"
    r"the information (?:required|called for|set forth))\b",
    re.IGNORECASE,
)
_XREF_TARGET_RE = re.compile(r"\b(?:note|item|part)\s+[\dIVX]", re.IGNORECASE)
_XREF_INCORPORATED_RE = re.compile(
    r"\b(?:is|are) (?:included|incorporated|set forth|contained|presented|described|discussed)"
    r"(?: herein)?(?: by reference)? in\b",
    re.IGNORECASE,
)
_SAFE_HARBOR_MARKERS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bforward-? ?looking statements?\b",
        r"\bprivate securities litigation reform act\b",
        r"\bsafe[- ]harbor\b",
        r"\bundue reliance\b",
        r"\b(?:undertakes?|assumes?) no (?:obligation|duty)\b"
        r"|\bno (?:obligation|duty) to (?:publicly )?(?:update|revise)\b",
        r"\bactual (?:results|events|outcomes) (?:could|may|might|will) differ materially\b",
        r"\bsection 27a of the securities act\b"
        r"|\bsection 21e of the (?:securities )?exchange act\b",
        r"\b(?:words|expressions) (?:such as|like)\b",
    )
)
_TRADEMARK_MARKERS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:is|are) (?:registered )?trademarks?\b|\btrademarks? of\b",
        r"\brespective (?:owners|holders|companies)\b",
        r"\bfor (?:identification|informational|reference) purposes only\b",
    )
)
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z])")


def split_paragraphs(text: str) -> list[str]:
    """Normalized paragraphs, with boilerplate and numeric-table noise filtered out.

    The input gets the same cleaning as ``normalize_text`` (raw or already-normalized text
    both work). Blank lines separate paragraphs. Inside a block, a line continues the
    previous line (soft wrap, joined with a space) when the previous line has no terminal
    punctuation and is either long (>= 60 % of the block's longest line and >= 40 chars) or
    followed by a lower-case start; otherwise each line starts a new paragraph
    (single-newline paragraphs, bullet items). Table rows are never joined: lines that end
    in a figure, and - in raw text - lines with >= 2 column gaps (runs of 2+ spaces).
    A table header row (a single tabular line whose cells are all short labels, e.g. "Three
    months ended September 30, | Secured by real estate | ... | Total") is dropped. A run of
    bullet items that follows a lead-in ending in ``:`` is appended to the lead-in (items
    joined with "; " unless already punctuated), together with connector lines such as
    "largely offset by", so drivers and offsets keep their context; a run stops at the first
    other paragraph, after ``_BULLET_RUN_MAX_ITEMS`` items or at ``MAX_PARAGRAPH_CHARS``.
    Leading bullet markers are dropped, and every paragraph for which ``is_boilerplate`` is
    true is removed. Order is preserved.
    """
    paragraphs: list[str] = []
    for block in _normalize_blocks(text):
        longest = max(len(line.text) for line in block)
        current = block[0].text
        lines_in_current = [block[0]]
        for prev, line in itertools.pairwise(block):
            if _soft_wrap(prev, line, longest):
                current = f"{current} {line.text}"
                lines_in_current.append(line)
            else:
                if not _is_header_row(lines_in_current):
                    paragraphs.append(current)
                current = line.text
                lines_in_current = [line]
        if not _is_header_row(lines_in_current):
            paragraphs.append(current)
    out: list[str] = []
    for paragraph in _join_bullet_runs(paragraphs):
        paragraph = paragraph[2:] if paragraph.startswith("- ") else paragraph
        paragraph = " ".join(paragraph.split())
        if not is_boilerplate(paragraph):
            out.append(paragraph)
    return out


def _is_header_row(lines: Sequence[_Line]) -> bool:
    return len(lines) == 1 and lines[0].label_row


_BULLET_RUN_MAX_ITEMS = 10
_CONNECTOR_RE = re.compile(
    r"^(?:partially|largely|predominantly|mostly|substantially|more than|in part)?\s*"
    r"offset by:?$",
    re.IGNORECASE,
)
_JOINED_END_RE = re.compile(r"(?:[.;,:!?][\"')\]]*|\b(?:and|or|by))$", re.IGNORECASE)


def _join_bullet_runs(paragraphs: Sequence[str]) -> list[str]:
    """Append bullet items (and "offset by" connectors) to a preceding lead-in ending in
    ``:``; see ``split_paragraphs``."""
    out: list[str] = []
    i = 0
    while i < len(paragraphs):
        lead = paragraphs[i]
        i += 1
        if not lead.rstrip().endswith(":"):
            out.append(lead)
            continue
        joined, items = lead.rstrip(), 0
        while i < len(paragraphs) and items < _BULLET_RUN_MAX_ITEMS:
            nxt = paragraphs[i].strip()
            is_item = nxt.startswith("- ")
            if not is_item and not _CONNECTOR_RE.match(nxt):
                break
            piece = nxt[2:].strip() if is_item else nxt
            sep = " " if _JOINED_END_RE.search(joined) else "; "
            if not piece or len(joined) + len(sep) + len(piece) > MAX_PARAGRAPH_CHARS:
                break
            joined = f"{joined}{sep}{piece}"
            items += int(is_item)
            i += 1
        out.append(joined)
    return out


def _soft_wrap(prev: _Line, line: _Line, longest: int) -> bool:
    if prev.tabular or line.tabular or _ends_with_number(prev.text):
        return False
    if _TERMINAL_RE.search(prev.text) or _STARTS_LIST_ITEM_RE.match(line.text):
        return False
    if line.text[:1].islower():
        return True
    return len(prev.text) >= 40 and len(prev.text) >= 0.6 * longest


def is_boilerplate(paragraph: str) -> bool:
    """True for headings, page furniture, cross-reference stubs and table/number noise.

    Rules (any one suffices):

    * empty, page-number / running-footer lines, "Table of Contents" lines;
    * fewer than 4 alphabetic words ("None.", "Not applicable.", "(1)");
    * table-like: more than 40 % of whitespace tokens contain a digit or are pure symbols,
      fewer than half of the non-space characters are letters, or an unpunctuated row that
      starts or ends with a figure ("Total net revenue $ 13,377 $ 9,246");
    * headings: no terminal punctuation and <= 12 words, or <= 25 words that are mostly
      capitalized (title / upper case), or an "Item 7. ..." style heading of <= 20 words;
    * cross-reference stubs: starts like "See ...", "Refer to ...", "For additional
      information ..." (or "... is included in Note 5") with < 15 words, or <= 30 words in
      a single sentence that points at a Note/Item/Part;
    * generic safe-harbor boilerplate: >= 2 distinct forward-looking-statement markers
      (PSLRA, "undue reliance", "undertake no obligation", ...), or a trademark notice.
    """
    p = " ".join(paragraph.split())
    if not p:
        return True
    if _is_page_furniture(p) or _TOC_RE.fullmatch(p):
        return True
    words = _ALPHA_WORD_RE.findall(p)
    n_words = len(words)
    if n_words < 4:
        return True
    if _looks_numeric(p) or _is_figure_row(p):
        return True
    non_space = len(p) - p.count(" ")  # whitespace was collapsed to single spaces above
    if non_space and sum(map(str.isalpha, p)) / non_space < 0.5:
        return True
    terminal = bool(_TERMINAL_RE.search(p))
    if not terminal:
        if n_words <= 12:
            return True
        if n_words <= 25 and sum(w[0].isupper() for w in words) / n_words >= 0.6:
            return True
    if _ITEM_HEADING_RE.match(p) and n_words <= 20:
        return True
    if _is_cross_reference(p, n_words):
        return True
    if sum(1 for rx in _SAFE_HARBOR_MARKERS if rx.search(p)) >= 2:
        return True
    return sum(1 for rx in _TRADEMARK_MARKERS if rx.search(p)) >= 2


def _is_cross_reference(p: str, n_words: int) -> bool:
    starts = bool(_XREF_START_RE.match(p))
    if n_words < 15 and (starts or _XREF_INCORPORATED_RE.search(p)):
        return True
    single_sentence = not _SENTENCE_END_RE.search(p)
    return starts and n_words <= 30 and single_sentence and bool(_XREF_TARGET_RE.search(p))


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+(?:'[a-z]+)?")
# fmt: off
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "nor", "but", "of", "to", "in", "on", "for", "by", "with",
    "as", "at", "from", "into", "onto", "than", "that", "this", "these", "those", "is", "are",
    "was", "were", "be", "been", "being", "it", "its", "our", "we", "us", "you", "your", "they",
    "their", "them", "he", "she", "his", "her", "which", "who", "whom", "whose", "such", "may",
    "might", "could", "would", "can", "will", "shall", "should", "not", "no", "any", "all",
    "other", "have", "has", "had", "do", "does", "did", "if", "so", "also", "there", "here",
    "each",
})
# fmt: on


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(text.lower()))


def _content_set(tokens: Sequence[str]) -> frozenset[str]:
    content = frozenset(t for t in tokens if t not in _STOPWORDS)
    return content if content else frozenset(tokens)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def _combine(jaccard: float, ratio: float) -> float:
    return 0.5 * jaccard + 0.5 * ratio


def similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] combining token Jaccard and ``difflib.SequenceMatcher``.

    ``similarity = 0.5 * J + 0.5 * R`` where, over lower-cased word tokens (words, and
    numbers such as ``13.4`` / ``1,234`` as single tokens):

    * ``J`` = Jaccard index of the two token *sets* after removing common English stop words
      (falls back to all tokens when a side has only stop words);
    * ``R`` = ``difflib.SequenceMatcher(None, tokens_a, tokens_b, autojunk=False).ratio()``
      on the full token *sequences* (order-aware, word level).

    Identical token sequences score 1.0; texts without any tokens score 1.0 when equal
    (after stripping) and 0.0 otherwise.
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 1.0 if (not ta and not tb and a.strip() == b.strip()) else 0.0
    if ta == tb:
        return 1.0
    j = _jaccard(_content_set(ta), _content_set(tb))
    r = difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()
    return _clamp01(_combine(j, r))


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------

_FrozenRadar = tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class _Topic:
    name: str
    patterns: tuple[re.Pattern[str], ...]
    exclusions: tuple[re.Pattern[str], ...] = ()  # sentence-level (default radar only)


_CompiledRadar = tuple[_Topic, ...]


def _freeze_radar(radar: Radar) -> _FrozenRadar:
    if not isinstance(radar, Mapping):
        raise ValueError(
            f"radar must be a mapping of topic -> list of regex patterns, got "
            f"{type(radar).__name__}"
        )
    frozen: list[tuple[str, tuple[str, ...]]] = []
    for topic, patterns in radar.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"radar topic names must be non-empty strings, got {topic!r}")
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise ValueError(
                f"radar topic {topic!r}: patterns must be a list of regex strings, got "
                f"{type(patterns).__name__}"
            )
        if not patterns:
            raise ValueError(f"radar topic {topic!r} has no patterns")
        for pattern in patterns:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(
                    f"radar topic {topic!r}: every pattern must be a non-empty string, "
                    f"got {pattern!r}"
                )
        frozen.append((topic, tuple(patterns)))
    if not frozen:
        raise ValueError("radar must define at least one topic")
    return tuple(frozen)


def _compile_patterns(topic: str, patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    regexes: list[re.Pattern[str]] = []
    for pattern in patterns:
        try:
            regexes.append(re.compile(pattern, re.IGNORECASE))
        except re.error as exc:
            raise ValueError(f"radar topic {topic!r}: invalid regex {pattern!r}: {exc}") from exc
    return tuple(regexes)


@lru_cache(maxsize=64)
def _compile_frozen(frozen: _FrozenRadar, exclusions: _FrozenRadar = ()) -> _CompiledRadar:
    excluded = dict(exclusions)
    return tuple(
        _Topic(
            topic,
            _compile_patterns(topic, patterns),
            _compile_patterns(topic, excluded.get(topic, ())),
        )
        for topic, patterns in frozen
    )


_FROZEN_DEFAULT_EXCLUSIONS: _FrozenRadar = tuple(
    (topic, tuple(patterns)) for topic, patterns in DEFAULT_RADAR_EXCLUSIONS.items()
)


def _compiled_radar(radar: Radar | None) -> _CompiledRadar:
    """Validated, compiled (and cached) radar; raises ``ValueError`` on malformed input.

    Only the default radar (``None`` or ``DEFAULT_RADAR`` itself) gets the sentence-level
    ``DEFAULT_RADAR_EXCLUSIONS``; custom radars match exactly what their patterns say.
    """
    if radar is None or radar is DEFAULT_RADAR:
        return _compile_frozen(_freeze_radar(DEFAULT_RADAR), _FROZEN_DEFAULT_EXCLUSIONS)
    return _compile_frozen(_freeze_radar(radar))


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _match_topics(text: str, compiled: _CompiledRadar) -> list[str]:
    found: list[str] = []
    sentences: list[str] | None = None
    for topic in compiled:
        if not any(rx.search(text) for rx in topic.patterns):
            continue
        if topic.exclusions:
            if sentences is None:
                sentences = _split_sentences(text) or [text]
            if not any(
                any(rx.search(s) for rx in topic.patterns)
                and not any(ex.search(s) for ex in topic.exclusions)
                for s in sentences
            ):
                continue
        found.append(topic.name)
    return found


def radar_topics(radar: Radar | None = None) -> list[str]:
    """Topic names of ``radar`` (default radar when ``None``), in radar order."""
    return [topic.name for topic in _compiled_radar(radar)]


def tag_topics(text: str, radar: Radar | None = None) -> list[str]:
    """Radar topics (default radar when ``None``) whose patterns match ``text``, in radar order.

    Patterns are compiled with ``re.IGNORECASE`` (``(?-i:...)`` scopes case-sensitive
    parts). With the default radar a hit only counts when its sentence matches none of the
    topic's ``DEFAULT_RADAR_EXCLUSIONS`` (accounting-standard "guidance", macroeconomic or
    credit-rating "outlook"). Raises ``ValueError`` for a malformed radar.
    """
    if not text:
        _compiled_radar(radar)  # still validate
        return []
    return _match_topics(text, _compiled_radar(radar))


def _keyword_pattern(keyword: str) -> str:
    parts = keyword.split()
    body = r"\s+".join(re.escape(part) for part in parts)
    if keyword[-1].isalpha():
        body += r"(?:s|es)?"
    pattern = rf"(?<!\w){body}(?!\w)"
    letters = [c for c in keyword if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        pattern = f"(?-i:{pattern})"  # acronyms (AI, RPO, GPU) are case-sensitive
    return pattern


def radar_from_keywords(keywords: Sequence[str]) -> Radar:
    """Radar with one topic per plain keyword (escaped, whole-word, whitespace-tolerant).

    Matching is case-insensitive except for all-upper-case keywords (acronyms such as
    ``"AI"``/``"GPU"``), which must match exactly. A plural ``s``/``es`` suffix is accepted
    for keywords ending in a letter. Duplicate keywords are kept once (first wins). Raises
    ``ValueError`` for a bare string, a non-string / blank keyword, or an empty list.
    """
    if isinstance(keywords, (str, bytes)) or not isinstance(keywords, Sequence):
        raise ValueError("radar_from_keywords expects a list of keyword strings")
    radar: dict[str, tuple[str, ...]] = {}
    for keyword in keywords:
        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError(f"radar keywords must be non-empty strings, got {keyword!r}")
        topic = " ".join(keyword.split())
        radar.setdefault(topic, (_keyword_pattern(topic),))
    if not radar:
        raise ValueError("radar_from_keywords needs at least one keyword")
    _compiled_radar(radar)
    return radar


def load_radar(path: str | Path) -> Radar:
    """Load a custom radar from a JSON file.

    Accepted shapes: an object ``{"topic": ["regex", ...], ...}`` (patterns compiled
    case-insensitively, ``(?-i:...)`` for case-sensitive parts) or a list of plain keywords
    (``radar_from_keywords``). Every problem (unreadable file, invalid JSON, wrong shape,
    blank names, invalid regex) raises ``ValueError`` with an explanation.
    """
    file = Path(path)
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read radar file {file}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"radar file {file} is not valid JSON: {exc}") from exc
    try:
        if isinstance(data, list):
            return radar_from_keywords(data)
        if isinstance(data, dict):
            radar: dict[str, list[str]] = {}
            for topic, patterns in data.items():
                if not isinstance(patterns, list):
                    raise ValueError(
                        f"radar topic {topic!r}: expected a JSON list of regex strings, got "
                        f"{type(patterns).__name__}"
                    )
                radar[topic] = list(patterns)
            _compiled_radar(radar)
            return radar
    except ValueError as exc:
        raise ValueError(f"invalid radar file {file}: {exc}") from exc
    raise ValueError(
        f"invalid radar file {file}: expected a JSON object {{topic: [regex, ...]}} or a JSON "
        f"list of keywords, got {type(data).__name__}"
    )


# ---------------------------------------------------------------------------
# Materiality
# ---------------------------------------------------------------------------


def materiality_score(
    change_type: ChangeType,
    section_name: str,
    *,
    similarity_score: float,
    topics: Sequence[str],
    word_count: int,
    numeric_share: float = 0.0,
    changed_topics: Sequence[str] | None = None,
    semantic_flip: bool = False,
) -> float:
    """Deterministic materiality (higher = more material), rounded to 4 decimals::

        magnitude = 1.0                                         for added / removed
                  = FLOOR + (1 - FLOOR) * (1 - sim) / (1 - MODIFIED_MIN_SIMILARITY)
                                                                for modified (0.25 .. 1.0)
        topics    = min(TOPIC_BONUS_CAP, sum(TOPIC_WEIGHTS.get(t, DEFAULT_TOPIC_WEIGHT)))
        length    = LENGTH_FACTOR_MIN + (1 - LENGTH_FACTOR_MIN)
                    * min(words, LENGTH_FACTOR_FULL_WORDS) / LENGTH_FACTOR_FULL_WORDS
        numeric   = 1 - (1 - NUMERIC_ONLY_FACTOR) * numeric_share   (modified only)
        score     = SECTION_WEIGHTS[section] * length * magnitude * numeric
                    * (CHANGE_TYPE_WEIGHTS[change_type] + topics)

    Added and removed paragraphs carry full weight (quietly dropped risk language matters
    as much as new language); a modification scales with how much text changed
    (``FLOOR`` = ``MODIFIED_MAGNITUDE_FLOOR``) and is discounted by the share of changed
    tokens that are numbers (``numeric_share``, 0..1: routine figure updates are Python's
    job). Two exceptions for ``modified``:

    * a revised forward-looking statement - ``guidance`` or ``outlook`` among the topics of
      the changed sentences (``changed_topics``; defaults to ``topics``) - gets
      ``magnitude = 1`` and no numeric discount: a new guidance figure is a full change,
      and Python never computes guidance;
    * a ``semantic_flip`` (negation, modality or direction flip, see the module docstring)
      gets ``magnitude = 1``: a reversed claim is not a small change however few words moved.

    High-risk topics (going concern, material weakness 2.0; investigation, covenant 1.25;
    impairment, restructuring, litigation, guidance, outlook 1.0; others 0.5) add to the
    base weight. Risk Factors weigh 1.2, MD&A 1.0, other sections 1.0. ``words`` is the
    full (unclipped) length of the compared text.
    """
    numeric = 1.0
    if change_type == "modified":
        span = 1.0 - MODIFIED_MIN_SIMILARITY
        change = min(1.0, max(0.0, (1.0 - similarity_score) / span))
        magnitude = MODIFIED_MAGNITUDE_FLOOR + (1.0 - MODIFIED_MAGNITUDE_FLOOR) * change
        share = min(1.0, max(0.0, numeric_share))
        numeric = 1.0 - (1.0 - NUMERIC_ONLY_FACTOR) * share
        focus = topics if changed_topics is None else changed_topics
        if any(t in FORWARD_LOOKING_TOPICS for t in focus):
            magnitude, numeric = 1.0, 1.0
        elif semantic_flip:
            magnitude = 1.0
    else:
        magnitude = 1.0
    topic_bonus = min(
        TOPIC_BONUS_CAP, sum(TOPIC_WEIGHTS.get(t, DEFAULT_TOPIC_WEIGHT) for t in topics)
    )
    length = LENGTH_FACTOR_MIN + (1.0 - LENGTH_FACTOR_MIN) * (
        min(max(word_count, 0), LENGTH_FACTOR_FULL_WORDS) / LENGTH_FACTOR_FULL_WORDS
    )
    score = (
        SECTION_WEIGHTS.get(section_name, DEFAULT_SECTION_WEIGHT)
        * length
        * magnitude
        * numeric
        * (CHANGE_TYPE_WEIGHTS[change_type] + topic_bonus)
    )
    return round(score, 4) if math.isfinite(score) else 0.0


def _numeric_share(old_text: str, new_text: str) -> float:
    """Share of changed word tokens (replaced/inserted/deleted) that contain a digit."""
    a, b = _tokens(_comparison_key(old_text)), _tokens(_comparison_key(new_text))
    changed = numeric = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for token in (*a[i1:i2], *b[j1:j2]):
            changed += 1
            numeric += any(c.isdigit() for c in token)
    return numeric / changed if changed else 0.0


# ---------------------------------------------------------------------------
# Alignment & section diff
# ---------------------------------------------------------------------------

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_FULL_DATE_RE = re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}},?\s+\d{{4}}\b", re.IGNORECASE)
_QTD_LENGTH_RE = re.compile(r"\b(?:three|3)[\s-]+months?\b", re.I)
_YTD_LENGTH_RE = re.compile(r"\b(?:six|nine|twelve|6|9|12)[\s-]+months?\b", re.I)
_PERIOD_LENGTH_RE = re.compile(
    r"\b(?:(three|six|nine|twelve|3|6|9|12)\s+and\s+)?(three|six|nine|twelve|3|6|9|12)"
    r"[\s-]+months?\s+(?:ended|ending)\b",
    re.I,
)
#: Pairing-order penalty when one paragraph leads with a quarter ("three months ended") and
#: the other with a year-to-date period ("six / nine months ended"): KO repeats the same
#: segment sentence for both, and the one-token ``<qtd>``/``<ytd>`` mask alone can lose to
#: coincidental wording overlap. Only the greedy order and the 2-opt swaps use it; reported
#: similarities are unchanged and such a pair is still made when no better partner exists.
_PERIOD_MISMATCH_FACTOR = 0.75

#: Fuzzy matching evaluates, per paragraph, only the best candidates by Jaccard index.
_TOP_K_CANDIDATES = 8


def _comparison_key(paragraph: str) -> str:
    """Case-folded paragraph with full dates and period lengths masked.

    "As of September 26, 2026" vs "As of June 27, 2026" and "six months ended" vs "nine
    months ended" churn mechanically between consecutive reports. Period lengths keep two
    classes - quarter ("three months" -> ``<qtd> months``) and year-to-date ("six / nine /
    twelve months" -> ``<ytd> months``) - so a quarter paragraph is not paired with its
    year-to-date twin. Bare years, quarters and amounts are kept because they can carry
    real changes (e.g. a closing that slips).
    """
    key = _FULL_DATE_RE.sub("<date>", paragraph)
    key = _QTD_LENGTH_RE.sub("<qtd> months", key)
    key = _YTD_LENGTH_RE.sub("<ytd> months", key)
    return " ".join(key.casefold().split())


def _period_class(text: str) -> str | None:
    """``"qtd"`` / ``"ytd"`` from the first "N months ended" phrase in ``text``; ``None`` when
    there is none or it names both ("the three and nine months ended")."""
    match = _PERIOD_LENGTH_RE.search(text)
    if match is None:
        return None
    classes = {
        "qtd" if length.lower() in ("three", "3") else "ytd"
        for length in match.groups()
        if length is not None
    }
    return classes.pop() if len(classes) == 1 else None


@dataclass(frozen=True)
class _Para:
    index: int
    text: str
    key: str
    tokens: tuple[str, ...]
    content: frozenset[str]
    period: str | None = None

    @property
    def words(self) -> int:
        return len(self.text.split())


def _make_paras(paragraphs: Sequence[str]) -> list[_Para]:
    out: list[_Para] = []
    for i, text in enumerate(paragraphs):
        key = _comparison_key(text)
        tokens = _tokens(key)
        out.append(_Para(i, text, key, tokens, _content_set(tokens), _period_class(text)))
    return out


def _match_exact(old: list[_Para], new: list[_Para], pairs: dict[int, int]) -> None:
    """Pair identical comparison keys (moves included); fills ``pairs`` new_idx -> old_idx."""
    by_key: dict[str, list[int]] = defaultdict(list)
    for p in old:
        by_key[p.key].append(p.index)
    for p in new:
        bucket = by_key.get(p.key)
        if bucket:
            pairs[p.index] = bucket.pop(0)


def _match_splits(
    old: list[_Para], new: list[_Para], matched_old: set[int], matched_new: set[int]
) -> None:
    """Unchanged paragraphs that were split into (or merged from) 2-3 consecutive ones."""
    for whole_side, parts_side, matched_whole, matched_parts in (
        (old, new, matched_old, matched_new),  # split: one old -> several new
        (new, old, matched_new, matched_old),  # merge: several old -> one new
    ):
        wholes: dict[str, list[int]] = defaultdict(list)
        for p in whole_side:
            if p.index not in matched_whole:
                wholes[p.key].append(p.index)
        if not wholes:
            continue
        for start in range(len(parts_side)):
            for size in (2, 3):
                run = parts_side[start : start + size]
                if len(run) < size or any(p.index in matched_parts for p in run):
                    break
                bucket = wholes.get(" ".join(p.key for p in run))
                if bucket:
                    matched_whole.add(bucket.pop(0))
                    matched_parts.update(p.index for p in run)
                    break


_SCATTERED_MIN_TOKENS = 8
_SCATTERED_MIN_COVER = 0.9


def _match_scattered_splits(
    old: list[_Para], new: list[_Para], matched_old: set[int], matched_new: set[int]
) -> None:
    """Unchanged paragraphs split into pieces that are *not* consecutive (another paragraph
    was inserted or moved between them), and the symmetric merge.

    A remaining whole paragraph (>= 8 tokens) is unchanged when >= 2 remaining paragraphs of
    the other filing (>= 8 tokens each) appear verbatim inside it and together cover
    >= ``_SCATTERED_MIN_COVER`` of its tokens; the pieces are unchanged too.
    """
    for whole_side, parts_side, matched_whole, matched_parts in (
        (old, new, matched_old, matched_new),
        (new, old, matched_new, matched_old),
    ):
        candidates = [
            q
            for q in parts_side
            if q.index not in matched_parts and len(q.tokens) >= _SCATTERED_MIN_TOKENS
        ]
        if len(candidates) < 2:
            continue
        for whole in whole_side:
            if whole.index in matched_whole or len(whole.tokens) < _SCATTERED_MIN_TOKENS:
                continue
            pieces = [
                q
                for q in candidates
                if q.index not in matched_parts
                and len(q.key) < len(whole.key)
                and q.content <= whole.content
                and q.key in whole.key
            ]
            covered = sum(len(q.tokens) for q in pieces)
            if len(pieces) >= 2 and covered >= _SCATTERED_MIN_COVER * len(whole.tokens):
                matched_whole.add(whole.index)
                matched_parts.update(q.index for q in pieces)


def _match_fuzzy(
    old: list[_Para], new: list[_Para], matched_old: set[int], matched_new: set[int]
) -> list[tuple[int, int, float]]:
    """Greedy best-first pairing of the remaining paragraphs with similarity >= MIN.

    Only each paragraph's top-K partners by Jaccard index are scored with the full
    ``similarity`` (cheap set-size / ``real_quick_ratio`` / ``quick_ratio`` upper bounds
    prune the rest), so real 10-K risk-factor sections stay fast.
    """
    rest_old = [p for p in old if p.index not in matched_old]
    rest_new = [p for p in new if p.index not in matched_new]
    if not rest_old or not rest_new:
        return []

    jacc: dict[tuple[int, int], float] = {}
    by_new: dict[int, list[tuple[float, int]]] = defaultdict(list)
    by_old: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for pn in rest_new:
        for po in rest_old:
            j = _jaccard(po.content, pn.content)
            if j <= 0.0:
                continue
            jacc[(po.index, pn.index)] = j
            by_new[pn.index].append((j, po.index))
            by_old[po.index].append((j, pn.index))
    candidate_keys: set[tuple[int, int]] = set()
    for ni, partners in by_new.items():
        partners.sort(key=lambda t: (-t[0], t[1]))
        candidate_keys.update((oi, ni) for _, oi in partners[:_TOP_K_CANDIDATES])
    for oi, partners in by_old.items():
        partners.sort(key=lambda t: (-t[0], t[1]))
        candidate_keys.update((oi, ni) for _, ni in partners[:_TOP_K_CANDIDATES])

    old_by_idx = {p.index: p for p in rest_old}
    new_by_idx = {p.index: p for p in rest_new}
    n_old, n_new = max(len(old), 1), max(len(new), 1)
    scored_pairs: list[tuple[float, float, int, int]] = []
    matchers: dict[int, difflib.SequenceMatcher[str]] = {}
    for oi, ni in sorted(candidate_keys, key=lambda t: (t[1], t[0])):
        po, pn = old_by_idx[oi], new_by_idx[ni]
        j = jacc[(oi, ni)]
        la, lb = len(po.tokens), len(pn.tokens)
        if not la or not lb:
            continue
        if _combine(j, 2.0 * min(la, lb) / (la + lb)) < MODIFIED_MIN_SIMILARITY:
            continue
        sm = matchers.get(ni)
        if sm is None:
            sm = difflib.SequenceMatcher(None, autojunk=False)
            sm.set_seq2(pn.tokens)
            matchers[ni] = sm
        sm.set_seq1(po.tokens)
        if _combine(j, sm.quick_ratio()) < MODIFIED_MIN_SIMILARITY:
            continue
        sim = _clamp01(_combine(j, sm.ratio()))
        if sim < MODIFIED_MIN_SIMILARITY:
            continue
        drift = abs(oi / n_old - ni / n_new)
        scored_pairs.append((_pairing_score(po, pn, sim), drift, ni, oi, sim))

    scored_pairs.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
    result: list[tuple[int, int, float]] = []
    for _score, _drift, ni, oi, sim in scored_pairs:
        if oi in matched_old or ni in matched_new:
            continue
        matched_old.add(oi)
        matched_new.add(ni)
        result.append((oi, ni, sim))
    return _improve_by_swaps(result, old_by_idx, new_by_idx)


def _pairing_score(po: _Para, pn: _Para, sim: float) -> float:
    """``sim`` as used to order candidate pairs: penalized when one paragraph is about a
    quarter and the other about a year-to-date period (``_PERIOD_MISMATCH_FACTOR``)."""
    if po.period is not None and pn.period is not None and po.period != pn.period:
        return sim * _PERIOD_MISMATCH_FACTOR
    return sim


_SWAP_WINDOW = 4
_SWAP_MAX_ROUNDS = 5


def _improve_by_swaps(
    pairs: list[tuple[int, int, float]],
    old_by_idx: Mapping[int, _Para],
    new_by_idx: Mapping[int, _Para],
) -> list[tuple[int, int, float]]:
    """2-opt repair of greedy pairing between template-like paragraphs.

    Greedy best-first can cross two pairs ("Mac net sales increased" paired with "iPad net
    sales decreased" and vice versa) when the crossed similarity happens to be the single
    highest. For each accepted pair and the next ``_SWAP_WINDOW`` pairs (sorted by old
    index), the partners are swapped when both swapped pairs stay >= ``MODIFIED_MIN_SIMILARITY``
    and the summed pairing score (similarity with the quarter vs year-to-date penalty of
    :func:`_pairing_score`) strictly increases; repeated until stable (deterministic, at
    most ``_SWAP_MAX_ROUNDS`` rounds). Moved paragraphs stay supported: nothing forces a
    monotonic alignment.
    """
    if len(pairs) < 2:
        return pairs
    cache: dict[tuple[int, int], float] = {}

    def sim(oi: int, ni: int) -> float:
        key = (oi, ni)
        if key not in cache:
            po, pn = old_by_idx[oi], new_by_idx[ni]
            ratio = difflib.SequenceMatcher(None, po.tokens, pn.tokens, autojunk=False).ratio()
            cache[key] = _clamp01(_combine(_jaccard(po.content, pn.content), ratio))
        return cache[key]

    def score(oi: int, ni: int, s: float) -> float:
        return _pairing_score(old_by_idx[oi], new_by_idx[ni], s)

    ordered = sorted(pairs)
    for _ in range(_SWAP_MAX_ROUNDS):
        changed = False
        for i in range(len(ordered)):
            for j in range(i + 1, min(len(ordered), i + 1 + _SWAP_WINDOW)):
                (o1, n1, s1), (o2, n2, s2) = ordered[i], ordered[j]
                if (n1 < n2) == (o1 < o2):
                    continue  # not crossed: keep the greedy choice
                a, b = sim(o1, n2), sim(o2, n1)
                if (
                    min(a, b) >= MODIFIED_MIN_SIMILARITY
                    and score(o1, n2, a) + score(o2, n1, b)
                    > score(o1, n1, s1) + score(o2, n2, s2) + 1e-9
                ):
                    ordered[i], ordered[j] = (o1, n2, a), (o2, n1, b)
                    changed = True
        if not changed:
            break
    return ordered


def _contained_elsewhere(p: _Para, others: Sequence[_Para]) -> bool:
    """True when ``p`` (>= 8 tokens) appears verbatim inside a longer paragraph of the
    other filing: a split-off or merged fragment, not new or dropped language."""
    if len(p.tokens) < 8:
        return False
    return any(
        len(o.key) > len(p.key) and p.content <= o.content and p.key in o.key for o in others
    )


_SENTENCE_SPLIT_RE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")

#: A leftover paragraph is compared against sentence windows of its best hosts only when at
#: least this share of the smaller side (fragment or window) matches in runs of >= 3 tokens.
_FRAGMENT_MIN_COVERAGE = 0.5
_FRAGMENT_MIN_CONTAINMENT = 0.3
_FRAGMENT_HOSTS = 4
_REMAINDER_MIN_TOKENS = 8


@dataclass(frozen=True)
class _Sentences:
    texts: tuple[str, ...]
    tokens: tuple[tuple[str, ...], ...]

    def window(self, indices: Sequence[int]) -> tuple[str, tuple[str, ...]]:
        text = " ".join(self.texts[i] for i in indices)
        tokens = tuple(t for i in indices for t in self.tokens[i])
        return text, tokens


@dataclass(frozen=True)
class _Fragment:
    """A leftover paragraph matched to a sentence window of a host paragraph."""

    frag: int  # index of the leftover paragraph
    host: int  # index of the host paragraph (other filing)
    window: tuple[int, ...]  # host sentence indices
    sim: float


class _SentenceCache:
    def __init__(self, paras: Sequence[_Para]) -> None:
        self._paras = paras
        self._cache: dict[int, _Sentences] = {}

    def get(self, index: int) -> _Sentences:
        cached = self._cache.get(index)
        if cached is None:
            texts = tuple(
                s.strip() for s in _SENTENCE_SPLIT_RE.split(self._paras[index].text) if s.strip()
            )
            cached = _Sentences(texts, tuple(_tokens(_comparison_key(s)) for s in texts))
            self._cache[index] = cached
        return cached


def _token_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    if tuple(tokens_a) == tuple(tokens_b):
        return 1.0
    j = _jaccard(_content_set(tokens_a), _content_set(tokens_b))
    r = difflib.SequenceMatcher(None, tokens_a, tokens_b, autojunk=False).ratio()
    return _clamp01(_combine(j, r))


def _best_window(
    frag: _Para, sentences: _Sentences, claimed: set[int]
) -> tuple[float, tuple[int, ...]] | None:
    """Contiguous host sentence window that best matches ``frag`` (unclaimed sentences)."""
    if len(sentences.texts) < 2:
        return None
    host_tokens: list[str] = []
    sentence_of: list[int] = []
    for i, toks in enumerate(sentences.tokens):
        host_tokens.extend(toks)
        sentence_of.extend([i] * len(toks))
    if not host_tokens:
        return None
    sm = difflib.SequenceMatcher(None, host_tokens, frag.tokens, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
    if not blocks:
        return None
    first = sentence_of[min(b.a for b in blocks)]
    last = sentence_of[max(b.a + b.size for b in blocks) - 1]
    window = tuple(i for i in range(first, last + 1) if i not in claimed)
    if not window:
        return None
    window_len = sum(len(sentences.tokens[i]) for i in window)
    matched = sum(b.size for b in blocks)
    if matched < _FRAGMENT_MIN_COVERAGE * min(len(frag.tokens), window_len):
        return None
    best = _token_similarity(sentences.window(window)[1], frag.tokens)
    improved = True
    while improved and len(window) > 1:  # shrink while it helps (deterministic hill-climb)
        improved = False
        for candidate in (window[1:], window[:-1]):
            score = _token_similarity(sentences.window(candidate)[1], frag.tokens)
            if score > best + 1e-9:
                window, best, improved = candidate, score, True
                break
    return best, window


def _match_fragments(
    leftovers: Sequence[_Para],
    hosts: Sequence[_Para],
    host_sentences: _SentenceCache,
    claims: dict[int, set[int]],
) -> list[_Fragment]:
    """Pair leftover paragraphs with sentence windows of the other filing's paragraphs.

    Handles paragraphs that were split (or merged) *and* edited, which neither the exact
    split/merge pass nor 1:1 similarity can see. Fills ``claims`` (host -> sentences).
    """
    proposals: list[_Fragment] = []
    for frag in leftovers:
        if len(frag.tokens) < _REMAINDER_MIN_TOKENS or not frag.content:
            continue
        ranked: list[tuple[int, int]] = []
        for host in hosts:
            shared = len(frag.content & host.content)
            if host.content and shared >= _FRAGMENT_MIN_CONTAINMENT * min(
                len(frag.content), len(host.content)
            ):
                ranked.append((shared, host.index))
        ranked.sort(key=lambda t: (-t[0], t[1]))
        for _shared, host_index in ranked[:_FRAGMENT_HOSTS]:
            found = _best_window(frag, host_sentences.get(host_index), set())
            if found and found[0] >= MODIFIED_MIN_SIMILARITY:
                proposals.append(_Fragment(frag.index, host_index, found[1], found[0]))
    proposals.sort(key=lambda f: (-f.sim, f.frag, f.host))
    accepted: list[_Fragment] = []
    taken: set[int] = set()
    for proposal in proposals:
        if proposal.frag in taken:
            continue
        claimed = claims.setdefault(proposal.host, set())
        if claimed.intersection(proposal.window):
            continue
        claimed.update(proposal.window)
        taken.add(proposal.frag)
        accepted.append(proposal)
    return accepted


def _remainder(
    para: _Para, sentences: _SentenceCache, claimed: set[int] | None
) -> tuple[str, tuple[str, ...]]:
    """Text and tokens of ``para`` without the sentences claimed by fragments."""
    if not claimed:
        return para.text, para.tokens
    sents = sentences.get(para.index)
    keep = [i for i in range(len(sents.texts)) if i not in claimed]
    return sents.window(keep)


def _clip(text: str, limit: int = MAX_PARAGRAPH_CHARS) -> tuple[str, bool]:
    """Clip ``text`` to at most ``limit`` chars at a word boundary, ending with `` ...``."""
    if len(text) <= limit:
        return text, False
    budget = max(1, limit - len(_ELLIPSIS))
    cut = text[:budget]
    space = cut.rfind(" ")
    if space >= budget * 0.5:
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + _ELLIPSIS, True


# ---------------------------------------------------------------------------
# Material small edits (see the module docstring)
# ---------------------------------------------------------------------------

_NEGATORS = frozenset(
    {
        "not", "no", "never", "none", "nor", "neither", "cannot", "unable", "ineffective",
        "inadequate", "insufficient", "unlikely", "immaterial",
    }
)  # fmt: skip
#: Fixed phrases that contain a negator but negate nothing ("including, but not limited
#: to", "not only ... but also", "no later than", "no more than").
_NEGATION_EXCEPTIONS = frozenset(
    {("not", "limited"), ("not", "only"), ("no", "later"), ("no", "more"), ("no", "less")}
)
#: Modal classes: a change between classes is a modality flip; a swap inside the
#: hypothetical class ("may" -> "could", "Should taxes be assessed" -> "If taxes are
#: assessed") is not. "realized" (has/have/had) only counts next to another modal, so a
#: plain tense change ("expanded" -> "have expanded") is not a flip.
_MODAL_CLASSES: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(("may", "might", "could", "would", "should", "can", "if"), "hypothetical"),
        **dict.fromkeys(("will", "shall", "must"), "firm"),
        **dict.fromkeys(("has", "have", "had"), "realized"),
    }
)
_UP_WORDS = frozenset(
    {
        "increase", "increased", "increases", "increasing", "higher", "rise", "rises",
        "rising", "rose", "grow", "grows", "growing", "grew", "improve", "improved",
        "improves", "improving", "improvement", "expand", "expanded", "expanding",
        "expansion", "strengthen", "strengthened", "stronger", "favorable", "favorably",
        "accelerate", "accelerated", "accelerating", "more", "gain", "gains",
    }
)  # fmt: skip
_DOWN_WORDS = frozenset(
    {
        "decrease", "decreased", "decreases", "decreasing", "lower", "decline", "declined",
        "declines", "declining", "fall", "falls", "falling", "fell", "reduce", "reduced",
        "reduces", "reducing", "reduction", "worsen", "worsened", "deteriorate",
        "deteriorated", "deteriorating", "deterioration", "contraction", "weaken",
        "weakened", "weaker", "unfavorable", "unfavorably", "decelerate", "decelerated",
        "decelerating", "less", "fewer", "loss", "losses",
    }
)  # fmt: skip
_INTENSITY_WORDS = frozenset(
    {
        "material", "materially", "significant", "significantly", "substantial",
        "substantially", "severe", "severely", "adverse", "adversely",
    }
)  # fmt: skip
#: Opcodes with at most this many tokens per side are checked for flips (a long inserted
#: sentence that merely contains "not" is a clause change, not a negation flip).
_FLIP_MAX_TOKENS = 6
#: Content (non-stop-word, non-numeric) tokens that make an inserted / deleted / rewritten
#: span a clause change.
_CLAUSE_MIN_CONTENT_TOKENS = 6
_MASK_TOKENS = frozenset({"date", "qtd", "ytd", "months"})
_YEAR_RE = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True)
class _SentenceTokens:
    texts: tuple[str, ...]
    tokens: tuple[str, ...]  # comparison-key tokens of all sentences, in order
    owner: tuple[int, ...]  # sentence index of each token

    def window(self, indices: set[int]) -> tuple[str, tuple[str, ...]]:
        """Text (non-adjacent groups joined by " ... ") and tokens of the given sentences."""
        if not indices:
            return "", ()
        groups: list[list[int]] = []
        for i in sorted(indices):
            if groups and i == groups[-1][-1] + 1:
                groups[-1].append(i)
            else:
                groups.append([i])
        text = " ... ".join(" ".join(self.texts[i] for i in group) for group in groups)
        tokens = tuple(t for t, o in zip(self.tokens, self.owner, strict=True) if o in indices)
        return text, tokens

    def span(self, start: int, end: int, *, context: bool) -> set[int]:
        """Sentences overlapping tokens ``[start, end)``; with ``context`` (an insertion or
        deletion) also the sentences on both sides of the gap."""
        indices = set(self.owner[start:end])
        if context:
            if start > 0:
                indices.add(self.owner[start - 1])
            if end < len(self.owner):
                indices.add(self.owner[end])
        return indices


def _sentence_tokens(text: str) -> _SentenceTokens:
    texts = tuple(_split_sentences(text)) or (text.strip(),)
    tokens: list[str] = []
    owner: list[int] = []
    for i, sentence in enumerate(texts):
        sentence_tokens = _tokens(_comparison_key(sentence))
        tokens.extend(sentence_tokens)
        owner.extend([i] * len(sentence_tokens))
    return _SentenceTokens(texts, tuple(tokens), tuple(owner))


@dataclass(frozen=True)
class _EditProfile:
    """What changed between two paired texts (see ``_edit_profile``)."""

    reasons: tuple[str, ...]  # material-small-edit reasons (empty: trivial)
    flip: bool  # negation / modality flip, or a direction flip without figure changes
    numeric_share: float  # share of changed tokens that contain a digit
    changed_topics: tuple[str, ...]  # radar topics of the changed sentences (both sides)
    old_window: str  # changed sentences (material spans only; "" when not material)
    new_window: str
    window_similarity: float

    @property
    def material(self) -> bool:
        return bool(self.reasons)


def _negations(tokens: Sequence[str], start: int, end: int) -> int:
    """Negators in ``tokens[start:end]`` (the next token, even past ``end``, rules out
    fixed phrases such as "not limited to")."""
    count = 0
    for i in range(start, end):
        token = tokens[i]
        if token not in _NEGATORS and not token.endswith("n't"):
            continue
        if i + 1 < len(tokens) and (token, tokens[i + 1]) in _NEGATION_EXCEPTIONS:
            continue
        count += 1
    return count


def _modal_counts(tokens: Sequence[str]) -> Counter[str]:
    return Counter(_MODAL_CLASSES[t] for t in tokens if t in _MODAL_CLASSES)


def _is_direction_flip(a: Sequence[str], b: Sequence[str]) -> bool:
    up_a, up_b = any(t in _UP_WORDS for t in a), any(t in _UP_WORDS for t in b)
    down_a, down_b = any(t in _DOWN_WORDS for t in a), any(t in _DOWN_WORDS for t in b)
    return (up_a and down_b and not up_b) or (down_a and up_b and not down_b)


def _content_count(tokens: Sequence[str]) -> int:
    return sum(
        1
        for t in tokens
        if t not in _STOPWORDS and t not in _MASK_TOKENS and not any(c.isdigit() for c in t)
    )


@dataclass(frozen=True)
class _Op:
    old_span: tuple[str, ...]
    new_span: tuple[str, ...]
    old_sents: set[int]
    new_sents: set[int]
    small: bool
    negators: bool  # a negator on either side
    modal: bool  # a modal on either side
    intensity: bool  # an intensity word on either side
    direction: bool
    figures: bool  # a changed figure other than a bare year


def _edit_profile(
    old_text: str, new_text: str, compiled: _CompiledRadar, *, detailed: bool
) -> _EditProfile:
    """Opcode-level profile of a paired edit (``difflib`` opcodes over the comparison-key
    tokens of both texts' sentences).

    Negation, modality and intensity changes are netted over all small opcodes (<=
    ``_FLIP_MAX_TOKENS`` tokens per side), so a rephrasing that moves a "not" or swaps "may"
    for "could" is not a flip; direction flips are checked per opcode. Always computed:
    ``flip`` (for ``materiality_score``), the numeric share of the changed tokens and the
    radar topics of the changed sentences. With ``detailed`` (pairs above
    ``MODIFIED_MAX_SIMILARITY``) also the material-small-edit ``reasons`` and the changed
    sentence windows; see the module docstring for the rules.
    """
    a, b = _sentence_tokens(old_text), _sentence_tokens(new_text)
    opcodes = difflib.SequenceMatcher(None, a.tokens, b.tokens, autojunk=False).get_opcodes()
    changed = numeric = negation_delta = intensity_delta = 0
    modal_old: Counter[str] = Counter()
    modal_new: Counter[str] = Counter()
    ops: list[_Op] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        old_span, new_span = a.tokens[i1:i2], b.tokens[j1:j2]
        digits = [t for t in (*old_span, *new_span) if any(c.isdigit() for c in t)]
        changed += len(old_span) + len(new_span)
        numeric += len(digits)
        small = len(old_span) <= _FLIP_MAX_TOKENS and len(new_span) <= _FLIP_MAX_TOKENS
        neg_old, neg_new = _negations(a.tokens, i1, i2), _negations(b.tokens, j1, j2)
        counts_old, counts_new = _modal_counts(old_span), _modal_counts(new_span)
        int_old = sum(t in _INTENSITY_WORDS for t in old_span)
        int_new = sum(t in _INTENSITY_WORDS for t in new_span)
        modal = any(cls != "realized" for cls in (*counts_old, *counts_new))
        if small:
            negation_delta += neg_new - neg_old
            intensity_delta += int_new - int_old
            if modal:
                modal_old.update(counts_old)
                modal_new.update(counts_new)
        context = tag != "replace"
        ops.append(
            _Op(
                old_span,
                new_span,
                a.span(i1, i2, context=context),
                b.span(j1, j2, context=context),
                small,
                negators=bool(neg_old or neg_new),
                modal=modal,
                intensity=bool(int_old or int_new),
                direction=small and _is_direction_flip(old_span, new_span),
                figures=any(not _YEAR_RE.fullmatch(t) for t in digits),
            )
        )

    negation = negation_delta != 0
    modality = +modal_old != +modal_new
    intensity = intensity_delta != 0
    direction = any(op.direction for op in ops)
    topic_cache: dict[tuple[str, tuple[int, ...]], frozenset[str]] = {}

    def topics_of(side: str, sents: _SentenceTokens, indices: set[int]) -> frozenset[str]:
        key = (side, tuple(sorted(indices)))
        if key not in topic_cache:
            topic_cache[key] = frozenset(_match_topics(sents.window(indices)[0], compiled))
        return topic_cache[key]

    reasons: set[str] = set()
    material_old: set[int] = set()
    material_new: set[int] = set()
    touched_old: set[int] = set()
    touched_new: set[int] = set()
    for op in ops:
        touched_old |= op.old_sents
        touched_new |= op.new_sents
        if not detailed:
            continue
        op_reasons: list[str] = []
        if op.small and negation and op.negators:
            op_reasons.append("negation")
        if op.small and modality and op.modal:
            op_reasons.append("modality")
        if op.small and intensity and op.intensity:
            op_reasons.append("intensity")
        if op.direction:
            op_reasons.append("direction")
        content = max(_content_count(op.old_span), _content_count(op.new_span))
        if content >= _CLAUSE_MIN_CONTENT_TOKENS:
            op_reasons.append("clause")
        old_topics = topics_of("old", a, op.old_sents)
        new_topics = topics_of("new", b, op.new_sents)
        if old_topics != new_topics:
            op_reasons.append("topic")
        if op.figures and FORWARD_LOOKING_TOPICS & (old_topics | new_topics):
            op_reasons.append("guidance figure")
        if op_reasons:
            reasons.update(op_reasons)
            material_old |= op.old_sents
            material_new |= op.new_sents

    changed_topics = topics_of("old", a, touched_old) | topics_of("new", b, touched_new)
    old_window = new_window = ""
    window_similarity = 0.0
    if reasons:
        old_window, old_tokens = a.window(material_old)
        new_window, new_tokens = b.window(material_new)
        window_similarity = _token_similarity(old_tokens, new_tokens)
    return _EditProfile(
        reasons=tuple(sorted(reasons)),
        flip=negation or modality or (direction and numeric == 0),
        numeric_share=numeric / changed if changed else 0.0,
        changed_topics=tuple(t.name for t in compiled if t.name in changed_topics),
        old_window=old_window,
        new_window=new_window,
        window_similarity=window_similarity,
    )


def _make_diff(
    section_name: str,
    change_type: ChangeType,
    *,
    old_index: int | None,
    new_index: int | None,
    old_text: str | None,
    new_text: str | None,
    sim: float,
    compiled: _CompiledRadar,
    profile: _EditProfile | None = None,
) -> ParagraphDiff:
    topics_found: set[str] = set()
    for text in (old_text, new_text):
        if text:
            topics_found.update(_match_topics(text, compiled))
    topics = [topic.name for topic in compiled if topic.name in topics_found]
    words = max(len((old_text or "").split()), len((new_text or "").split()))
    if change_type == "modified" and old_text is not None and new_text is not None:
        if profile is None:
            profile = _edit_profile(old_text, new_text, compiled, detailed=False)
        score = materiality_score(
            change_type,
            section_name,
            similarity_score=sim,
            topics=topics,
            word_count=words,
            numeric_share=profile.numeric_share,
            changed_topics=profile.changed_topics,
            semantic_flip=profile.flip,
        )
    else:
        score = materiality_score(
            change_type, section_name, similarity_score=sim, topics=topics, word_count=words
        )
    truncated = False
    if old_text is not None:
        old_text, cut = _clip(old_text)
        truncated |= cut
    if new_text is not None:
        new_text, cut = _clip(new_text)
        truncated |= cut
    return ParagraphDiff(
        section_name=section_name,
        change_type=change_type,
        similarity_score=round(sim, 4) if change_type == "modified" else 0.0,
        old_text=old_text,
        new_text=new_text,
        flagged_topics=topics,
        materiality_score=score,
        old_index=old_index,
        new_index=new_index,
        truncated=truncated,
    )


def diff_section(
    section_name: str, old_text: str, new_text: str, *, radar: Radar | None = None
) -> list[ParagraphDiff]:
    """All paragraph-level diffs for one section (unranked, uncapped).

    Both texts go through ``split_paragraphs``; ``old_index``/``new_index`` are positions in
    those filtered paragraph lists. Alignment, in order:

    1. exact: equal comparison keys (case-folded, full dates and quarter / year-to-date
       period lengths masked) are unchanged, wherever they moved;
    2. split/merge: an unchanged paragraph split into (or merged from) 2-3 consecutive
       paragraphs is unchanged; so is one whose verbatim pieces reappear non-consecutively
       (another paragraph inserted between them) and cover >= 90 % of its tokens;
    3. fuzzy 1:1: remaining pairs scored with ``similarity`` (on comparison keys) and paired
       greedily best-first (ties: smaller relative-position drift, then indices), then
       crossed neighbouring pairs are swapped when that raises the summed similarity;
    4. fragments: a leftover paragraph that is mostly an (edited) part of a longer,
       *changed* paragraph of the other filing is compared with that paragraph's best
       contiguous sentence window, so a paragraph split or merged *and* edited yields
       precise ``modified`` diffs (``old_text``/``new_text`` hold the window;
       ``old_index``/``new_index`` the host); the sentences a fragment claims are excluded
       from the host's own comparison. Unchanged paragraphs never host fragments;
    5. classification: ``MODIFIED_MIN_SIMILARITY``..``MODIFIED_MAX_SIMILARITY`` is
       ``modified``; above it the edit is trivial and dropped unless it is a material small
       edit (module docstring), reported as its changed sentences; unmatched new paragraphs
       are ``added`` and unmatched old ones ``removed`` (verbatim fragments of a paragraph
       of the other filing excepted).

    Diffs are returned in document order (added/modified by ``new_index``, then removed by
    ``old_index``) with topics, materiality and clipping applied.
    """
    compiled = _compiled_radar(radar)
    return _diff_paragraphs(
        section_name,
        split_paragraphs(old_text or ""),
        split_paragraphs(new_text or ""),
        compiled,
    )


def _diff_paragraphs(
    section_name: str,
    old_paragraphs: Sequence[str],
    new_paragraphs: Sequence[str],
    compiled: _CompiledRadar,
) -> list[ParagraphDiff]:
    old = _make_paras(old_paragraphs)
    new = _make_paras(new_paragraphs)

    exact: dict[int, int] = {}
    _match_exact(old, new, exact)
    matched_new: set[int] = set(exact)
    matched_old: set[int] = set(exact.values())
    _match_splits(old, new, matched_old, matched_new)
    _match_scattered_splits(old, new, matched_old, matched_new)
    # Unchanged paragraphs (exact / split / merge matches) must not host fragments: a new
    # paragraph that reuses one sentence of an unchanged paragraph is added, not modified.
    unchanged_old, unchanged_new = set(matched_old), set(matched_new)
    pairs = _match_fuzzy(old, new, matched_old, matched_new)

    old_sentences, new_sentences = _SentenceCache(old), _SentenceCache(new)
    old_claims: dict[int, set[int]] = {}
    new_claims: dict[int, set[int]] = {}
    left_new = [p for p in new if p.index not in matched_new and not _contained_elsewhere(p, old)]
    split_hosts = [p for p in old if p.index not in unchanged_old]
    splits = _match_fragments(left_new, split_hosts, old_sentences, old_claims)
    split_frags = {f.frag for f in splits}
    left_old = [
        p
        for p in old
        if p.index not in matched_old
        and p.index not in old_claims
        and not _contained_elsewhere(p, new)
    ]
    merge_hosts = [p for p in new if p.index not in split_frags and p.index not in unchanged_new]
    merges = _match_fragments(left_old, merge_hosts, new_sentences, new_claims)
    merge_frags = {f.frag for f in merges}

    ordered: list[tuple[tuple[int, int], ParagraphDiff]] = []

    def emit(
        change: ChangeType,
        oi: int | None,
        ni: int | None,
        old_text: str | None,
        new_text: str | None,
        sim: float = 0.0,
        profile: _EditProfile | None = None,
    ) -> None:
        diff = _make_diff(
            section_name,
            change,
            old_index=oi,
            new_index=ni,
            old_text=old_text,
            new_text=new_text,
            sim=sim,
            compiled=compiled,
            profile=profile,
        )
        position = (0, ni) if ni is not None else (1, oi if oi is not None else 0)
        ordered.append((position, diff))

    def emit_modified(oi: int, ni: int, old_text: str, new_text: str, sim: float) -> None:
        """``modified`` within the band; above it only a material small edit, reported as
        its changed sentences."""
        if sim <= MODIFIED_MAX_SIMILARITY:
            emit("modified", oi, ni, old_text, new_text, sim)
            return
        profile = _edit_profile(old_text, new_text, compiled, detailed=True)
        if profile.material and profile.old_window and profile.new_window:
            emit(
                "modified",
                oi,
                ni,
                profile.old_window,
                profile.new_window,
                profile.window_similarity,
                profile,
            )

    for oi, ni, sim in pairs:
        old_text, new_text = old[oi].text, new[ni].text
        if old_claims.get(oi) or new_claims.get(ni):
            r_old_text, r_old_tokens = _remainder(old[oi], old_sentences, old_claims.get(oi))
            r_new_text, r_new_tokens = _remainder(new[ni], new_sentences, new_claims.get(ni))
            r_sim = _token_similarity(r_old_tokens, r_new_tokens)
            if r_sim >= sim and r_old_text and r_new_text:
                old_text, new_text, sim = r_old_text, r_new_text, r_sim
        emit_modified(oi, ni, old_text, new_text, sim)
    for f in splits:
        window_text, _ = old_sentences.get(f.host).window(f.window)
        emit_modified(f.host, f.frag, window_text, new[f.frag].text, f.sim)
    for f in merges:
        window_text, _ = new_sentences.get(f.host).window(f.window)
        emit_modified(f.frag, f.host, old[f.frag].text, window_text, f.sim)
    for p in left_new:
        if p.index in split_frags:
            continue
        text, tokens = _remainder(p, new_sentences, new_claims.get(p.index))
        if len(tokens) >= _REMAINDER_MIN_TOKENS:
            emit("added", None, p.index, None, text)
    for p in old:
        if p.index in matched_old or p.index in merge_frags or _contained_elsewhere(p, new):
            continue
        text, tokens = _remainder(p, old_sentences, old_claims.get(p.index))
        if len(tokens) >= _REMAINDER_MIN_TOKENS:
            emit("removed", p.index, None, text, None)
    ordered.sort(key=lambda t: t[0])
    logger.debug(
        "%s: %d old / %d new paragraphs; %d exact, %d fuzzy, %d split and %d merge "
        "fragments; %d diffs",
        section_name,
        len(old),
        len(new),
        len(exact),
        len(pairs),
        len(splits),
        len(merges),
        len(ordered),
    )
    return [diff for _, diff in ordered]


# ---------------------------------------------------------------------------
# Ranking & filing-level result
# ---------------------------------------------------------------------------


def _section_order(name: str) -> tuple[int, str]:
    try:
        return CANONICAL_SECTIONS.index(name), name
    except ValueError:
        return len(CANONICAL_SECTIONS), name


def _rank_key(diff: ParagraphDiff) -> tuple[Any, ...]:
    missing = 1 << 30
    return (
        -diff.materiality_score,
        _section_order(diff.section_name),
        _CHANGE_TYPE_ORDER.get(diff.change_type, len(_CHANGE_TYPE_ORDER)),
        diff.new_index if diff.new_index is not None else missing,
        diff.old_index if diff.old_index is not None else missing,
    )


def rank_and_cap(
    diffs: Sequence[ParagraphDiff],
    max_diffs: int = DEFAULT_MAX_DIFFS,
    *,
    min_per_section: int = 0,
) -> list[ParagraphDiff]:
    """Sort by ``materiality_score`` (desc, stable) and keep at most ``max_diffs``.

    Ties break deterministically by canonical section order, change type (added, removed,
    modified), then ``new_index`` and ``old_index``. With ``min_per_section`` > 0 each
    section present in ``diffs`` first gets up to that many of its own best-ranked diffs
    (sections in canonical order, while slots remain); the remaining slots go by global
    rank. The kept list is always in global rank order, so "diff #N" numbering stays
    ranked. ``max_diffs`` and ``min_per_section`` must be >= 0.
    """
    if max_diffs < 0:
        raise ValueError(f"max_diffs must be >= 0, got {max_diffs}")
    if min_per_section < 0:
        raise ValueError(f"min_per_section must be >= 0, got {min_per_section}")
    ranked = sorted(diffs, key=_rank_key)
    if min_per_section == 0 or len(ranked) <= max_diffs:
        return ranked[:max_diffs]
    by_section: dict[str, list[int]] = defaultdict(list)
    for position, diff in enumerate(ranked):
        by_section[diff.section_name].append(position)
    keep: set[int] = set()
    for name in sorted(by_section, key=_section_order):
        for position in by_section[name][:min_per_section]:
            if len(keep) < max_diffs:
                keep.add(position)
    for position in range(len(ranked)):
        if len(keep) >= max_diffs:
            break
        keep.add(position)
    return [ranked[position] for position in sorted(keep)]


def _warning(code: str, message: str, severity: WarningSeverity = "warning") -> AnalysisWarning:
    return AnalysisWarning(source=_WARNING_SOURCE, code=code, message=message, severity=severity)


def _describe(sections: FilingSections) -> str:
    return f"{sections.filing.form} {sections.filing.accession_number}"


def _present(sections: FilingSections, name: str) -> bool:
    text = sections.sections.get(name)
    return isinstance(text, str) and bool(text.strip())


_FOOTNOTE_MARKER_RE = re.compile(r"^(?:\(?[a-z0-9]{1,2}\)\s*)+")
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+")


def _dedupe_text(text: str | None) -> str:
    if text is None:
        return ""
    key = " ".join(text.casefold().split())
    key = _FOOTNOTE_MARKER_RE.sub("", key)
    return _LEADING_ARTICLE_RE.sub("", key)


def _dedupe(diffs: Sequence[ParagraphDiff]) -> tuple[list[ParagraphDiff], int]:
    """Collapse diffs of one section with the same change type and text (ignoring case,
    leading footnote markers such as "(b)" and a leading article); the best-ranked copy is
    kept. Returns the kept diffs (in input order) and the number collapsed."""
    best: dict[tuple[str, str, str, str], ParagraphDiff] = {}
    for diff in sorted(diffs, key=_rank_key):
        key = (
            diff.section_name,
            diff.change_type,
            _dedupe_text(diff.old_text),
            _dedupe_text(diff.new_text),
        )
        best.setdefault(key, diff)
    kept_ids = {id(d) for d in best.values()}
    kept = [d for d in diffs if id(d) in kept_ids]
    return kept, len(diffs) - len(kept)


def _down_weight(diffs: Sequence[ParagraphDiff], factor: float) -> list[ParagraphDiff]:
    """Scale the materiality of added / removed diffs (modified ones are real edits)."""
    return [
        d.model_copy(update={"materiality_score": round(d.materiality_score * factor, 4)})
        if d.change_type in ("added", "removed")
        else d
        for d in diffs
    ]


def build_filing_diff(
    current: FilingSections,
    prior: FilingSections | None,
    *,
    comparison: ComparisonBasis = "sequential",
    radar: Radar | None = None,
    max_diffs: int = DEFAULT_MAX_DIFFS,
    earnings_release_text: str | None = None,
    transcript_text: str | None = None,
) -> FilingDiffResult:
    """Diff every canonical section present in both filings; record the rest in
    ``sections_missing``. ``diff_counts``/``section_counts``/``topic_counts``/
    ``total_diffs_before_cap`` describe the full (uncapped) set; ``diffs`` is the ranked,
    capped list. With ``prior=None`` the result has no diffs and a warning.

    Details:

    * Duplicates - diffs of one section with the same change type and text, e.g. the same
      footnote under markers (b)..(e) - are collapsed to their best-ranked copy *before*
      counting (``duplicate_diffs_collapsed`` info note), so ``total_diffs_before_cap`` ==
      ``sum(diff_counts.values())`` == the sum of every ``section_counts`` entry, and
      ``len(diffs) == min(max_diffs, total_diffs_before_cap)``.
    * ``diff_counts`` always has ``added``/``removed``/``modified`` keys, ``section_counts``
      every compared section with all three keys, and ``topic_counts`` every radar topic
      (zeros included).
    * Each section missing from either filing gets a ``section_missing`` warning. A section
      whose paragraph count differs by 10x or more gets ``section_size_mismatch`` (e.g. full
      risk factors vs a "no material changes" stub) and its added/removed diffs are
      down-weighted by ``SIZE_MISMATCH_FACTOR``. An unexpected failure diffing one section is
      recorded as ``section_diff_failed`` instead of aborting. With ``prior=None`` every
      canonical section is listed in ``sections_missing`` and a single ``no_prior_filing``
      warning is recorded.
    * The cap reserves ``int(max_diffs * SECTION_FLOOR_SHARE / len(sections_compared))``
      slots for each compared section (``rank_and_cap(min_per_section=...)``), so one noisy
      section cannot crowd the others out; the kept diffs stay in global rank order.

    The 8-K and transcript texts are passed through unchanged.
    """
    if max_diffs < 0:
        raise ValueError(f"max_diffs must be >= 0, got {max_diffs}")
    compiled = _compiled_radar(radar)
    topics = [topic.name for topic in compiled]
    warnings: list[AnalysisWarning] = []
    sections_compared: list[str] = []
    sections_missing: list[str] = []
    all_diffs: list[ParagraphDiff] = []

    if prior is None:
        sections_missing = list(CANONICAL_SECTIONS)
        warnings.append(
            _warning(
                "no_prior_filing",
                f"No prior filing to compare against {_describe(current)} ({comparison}); "
                "narrative diff skipped.",
            )
        )
    else:
        for name in CANONICAL_SECTIONS:
            in_current, in_prior = _present(current, name), _present(prior, name)
            if not (in_current and in_prior):
                sections_missing.append(name)
                absent = [
                    f"{label} filing ({_describe(sections)})"
                    for label, ok, sections in (
                        ("current", in_current, current),
                        ("prior", in_prior, prior),
                    )
                    if not ok
                ]
                detail = " and the ".join(absent)
                warnings.append(
                    _warning(
                        "section_missing",
                        f"Section '{name}' not found in the {detail}; it was not compared.",
                    )
                )
                continue
            sections_compared.append(name)
            try:
                old_paragraphs = split_paragraphs(prior.sections[name])
                new_paragraphs = split_paragraphs(current.sections[name])
                section_diffs = _diff_paragraphs(name, old_paragraphs, new_paragraphs, compiled)
            except Exception:  # degrade to a warning; never lose the whole bundle
                logger.exception("diffing section %r failed", name)
                warnings.append(
                    _warning(
                        "section_diff_failed",
                        f"Comparing the '{name}' section failed unexpectedly, so no changes "
                        "are reported for it.",
                    )
                )
                continue
            mismatch = _size_mismatch(name, len(old_paragraphs), len(new_paragraphs))
            if mismatch:
                warnings.append(_warning("section_size_mismatch", mismatch))
                section_diffs = _down_weight(section_diffs, SIZE_MISMATCH_FACTOR)
            all_diffs.extend(section_diffs)

    all_diffs, collapsed = _dedupe(all_diffs)
    if collapsed:
        warnings.append(
            _warning(
                "duplicate_diffs_collapsed",
                f"{collapsed} repeated change(s) with identical wording (for example the same "
                "footnote under different markers) were counted and listed once.",
                severity="info",
            )
        )

    diff_counts = {change: 0 for change in _CHANGE_TYPES}
    section_counts = {name: dict.fromkeys(_CHANGE_TYPES, 0) for name in sections_compared}
    topic_counts = dict.fromkeys(topics, 0)
    for diff in all_diffs:
        diff_counts[diff.change_type] += 1
        section_counts.setdefault(diff.section_name, dict.fromkeys(_CHANGE_TYPES, 0))
        section_counts[diff.section_name][diff.change_type] += 1
        for topic in diff.flagged_topics:
            if topic in topic_counts:
                topic_counts[topic] += 1

    floor = (
        int(max_diffs * SECTION_FLOOR_SHARE / len(sections_compared)) if sections_compared else 0
    )
    return FilingDiffResult(
        comparison=comparison,
        current_filing=current.filing,
        prior_filing=prior.filing if prior is not None else None,
        sections_compared=sections_compared,
        sections_missing=sections_missing,
        diffs=rank_and_cap(all_diffs, max_diffs, min_per_section=floor),
        diff_counts=diff_counts,
        total_diffs_before_cap=len(all_diffs),
        section_counts=section_counts,
        topic_counts=topic_counts,
        earnings_release_8k_text=earnings_release_text,
        transcript_text=transcript_text,
        warnings=warnings,
    )


def _size_mismatch(name: str, n_old: int, n_new: int) -> str | None:
    small, large = sorted((n_old, n_new))
    if large >= 20 and large >= 10 * max(small, 1):
        return (
            f"Section '{name}' has {n_new} comparable paragraphs in the current filing vs "
            f"{n_old} in the prior one; many added/removed diffs may reflect a format change "
            "(e.g. risk factors incorporated by reference) rather than new or dropped "
            "language, so they were down-weighted in the ranking."
        )
    return None
