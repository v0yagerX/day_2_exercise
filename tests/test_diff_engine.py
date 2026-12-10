"""Network-free tests for the narrative diff engine (Workstream C)."""

from __future__ import annotations

import difflib
import json
import random
import time
from typing import Any

import pytest

from earnings_analyzer import diff_engine as de
from earnings_analyzer.diff_engine import (
    DEFAULT_MAX_DIFFS,
    DEFAULT_RADAR,
    MAX_PARAGRAPH_CHARS,
    MODIFIED_MAX_SIMILARITY,
    MODIFIED_MIN_SIMILARITY,
    build_filing_diff,
    diff_section,
    extract_sections,
    is_boilerplate,
    load_radar,
    materiality_score,
    normalize_text,
    radar_from_keywords,
    rank_and_cap,
    similarity,
    split_paragraphs,
    tag_topics,
)
from earnings_analyzer.models import (
    DEFAULT_RADAR_TOPICS,
    SECTION_MDNA,
    SECTION_RISK_FACTORS,
    FilingSections,
    ParagraphDiff,
)
from tests.conftest import make_filing_ref

# ---------------------------------------------------------------------------
# Realistic SEC-style fixtures
# ---------------------------------------------------------------------------

CUSTOMER_TITLE = "The loss of a significant customer may have a material adverse effect on us."
CUSTOMER_OLD = (
    "A small number of customers account for a substantial portion of our net revenue. For "
    "example, one customer accounted for 14% of our consolidated net revenue for the year "
    "ended December 27, 2025. If any of these customers reduces its purchases, cancels orders "
    "or delays shipments, our business, financial condition and results of operations could "
    "be materially adversely affected."
)
CUSTOMER_NEW = (
    "A small number of customers account for a substantial portion of our net revenue, and we "
    "expect this concentration to increase as we ship data center accelerators at scale under "
    "multi-year agreements. For example, two customers accounted for 31% of our consolidated "
    "net revenue for the nine months ended September 26, 2026. If any of these customers "
    "reduces or delays its purchases, our business could be materially adversely affected."
)
EXPORT_OLD = (
    "Government actions and regulations such as export regulations, tariffs and trade "
    "protection measures may limit our ability to export our products to certain customers. "
    "In October 2023, the Bureau of Industry and Security issued requirements for the export "
    "of certain advanced computing items to China. These controls prevent us from shipping "
    "certain AMD Instinct integrated circuits and certain Versal FPGAs to China without a "
    "license, and future controls may extend to additional products."
)
EXPORT_TRIVIAL = EXPORT_OLD.replace("may limit our ability", "could limit our ability")
DEBT = (
    "Our indebtedness could adversely affect our financial position and prevent us from "
    "fulfilling our debt obligations. The agreements governing our notes and our revolving "
    "credit facility impose restrictions on us and require us to comply with certain financial "
    "covenants, which may limit our flexibility in operating our business."
)
SUPPLY = (
    "We depend on third-party manufacturers to produce our products. If these manufacturers "
    "are unable to provide sufficient wafers, substrates and assembly capacity on a timely "
    "basis, our ability to meet customer demand could be impaired and our revenue and margins "
    "could decline."
)
PANDEMIC = (
    "The COVID-19 pandemic disrupted our supply chain and the operations of our customers. A "
    "resurgence of the pandemic could again result in factory closures, logistics constraints "
    "and reduced demand for our products, which could adversely affect our results of "
    "operations."
)
INVESTIGATION = (
    "We are subject to an investigation by the U.S. Department of Justice regarding our sales "
    "practices in certain foreign jurisdictions, and in August 2026 we received a subpoena "
    "requesting documents. We are cooperating with the investigation, but we cannot predict "
    "its outcome, and any resulting litigation, fines or penalties could materially harm our "
    "business and reputation."
)
SAFE_HARBOR = (
    "This Quarterly Report on Form 10-Q contains forward-looking statements within the meaning "
    "of the Private Securities Litigation Reform Act of 1995. Investors are cautioned not to "
    "place undue reliance on these statements, and we undertake no obligation to update them."
)
SEGMENT_TABLE = (
    "Three Months Ended  Nine Months Ended\n"
    "September 26,  September 27,  September 26,  September 27,\n"
    "2026  2025  2026  2025\n"
    "(In millions)\n"
    "Data Center  $  8,546  $  4,341  $  21,039  $  11,255\n"
    "Client  2,949  2,750  8,896  7,543\n"
    "Gaming  773  1,298  2,272  3,067\n"
    "Total net revenue  $  13,377  $  9,246  $  35,166  $  24,369"
)


def _section(*paragraphs: str) -> str:
    """Join paragraphs the way edgartools ``Section.text()`` renders them."""
    return "\n\n".join(paragraphs)


RF_OLD = _section(
    "ITEM 1A.       RISK FACTORS",
    "Economic and Strategic Risks",
    CUSTOMER_TITLE,
    CUSTOMER_OLD,
    EXPORT_OLD,
    "27",
    DEBT,
    SUPPLY,
    PANDEMIC,
)
RF_NEW = _section(
    "ITEM 1A.       RISK FACTORS",
    "Economic and Strategic Risks",
    CUSTOMER_TITLE,
    CUSTOMER_NEW,
    EXPORT_TRIVIAL,
    "31",
    SUPPLY,
    INVESTIGATION,
    DEBT,  # moved, otherwise identical
)


def _by_type(diffs: list[ParagraphDiff], change_type: str) -> list[ParagraphDiff]:
    return [d for d in diffs if d.change_type == change_type]


def _diff(
    *,
    section: str = SECTION_RISK_FACTORS,
    change: str = "added",
    score: float = 1.0,
    old_index: int | None = None,
    new_index: int | None = 0,
) -> ParagraphDiff:
    return ParagraphDiff(
        section_name=section,
        change_type=change,  # type: ignore[arg-type]
        similarity_score=0.5 if change == "modified" else 0.0,
        old_text=None if change == "added" else "old text of the paragraph",
        new_text=None if change == "removed" else "new text of the paragraph",
        materiality_score=score,
        old_index=old_index,
        new_index=new_index,
    )


# ---------------------------------------------------------------------------
# normalize_text
# ---------------------------------------------------------------------------


class TestNormalizeText:
    def test_unicode_quotes_dashes_nbsp_and_symbols(self) -> None:
        raw = (
            "Management\u2019s \u201cbest\u201d estimate\u2014as of today\u2013is "
            "EPYC\u2122\u00a0based and AMD\u00ae\u2011branded\u2026"
        )
        out = normalize_text(raw)
        assert out == 'Management\'s "best" estimate - as of today-is EPYC based and AMD-branded...'
        assert out.isascii()

    def test_zero_width_and_fullwidth_characters(self) -> None:
        assert normalize_text("risk\u200bfactors\uff1b ok\u00ad") == "riskfactors; ok"

    def test_page_number_lines_removed(self) -> None:
        raw = _section(
            "First paragraph about our business and the markets in which we compete.",
            "12",
            "Page 13",
            "- 14 -",
            "15 | AMD 2026 Form 10-Q",
            "Apple Inc. | Q3 2026 Form 10-Q | 16",
            "F-7",
            "ii",
            "Second paragraph about our liquidity and capital resources going forward.",
        )
        out = normalize_text(raw)
        assert out.split("\n\n") == [
            "First paragraph about our business and the markets in which we compete.",
            "Second paragraph about our liquidity and capital resources going forward.",
        ]

    def test_roman_numeral_check_does_not_eat_words(self) -> None:
        assert normalize_text("civil") == "civil"
        assert normalize_text("mix") == "mix"

    def test_table_of_contents_lines_removed(self) -> None:
        raw = "Table of Contents\n\nOur revenue grew.\n\n[Table of Contents](#toc)\n\nINDEX"
        assert normalize_text(raw) == "Our revenue grew."

    def test_repeated_running_headers_removed(self) -> None:
        header = "Advanced Micro Devices, Inc. Quarterly Report"
        raw = _section(
            header,
            "The first paragraph discusses demand for our products in the quarter.",
            header,
            "The second paragraph discusses gross margin and operating expenses.",
            header,
        )
        assert header not in normalize_text(raw)
        assert "The second paragraph" in normalize_text(raw)

    def test_markdown_artifacts_stripped(self) -> None:
        raw = (
            "## Item 1A. Risk Factors\n\n"
            "**Competition** is *intense* and [our filings](https://www.sec.gov/x) say so \\$5.\n\n"
            "| Segment | 2026 | 2025 |\n|---|---:|---:|\n| Data Center | 8,546 | 4,341 |\n\n"
            "> quoted `code` text\n\n---"
        )
        out = normalize_text(raw)
        assert out.split("\n\n") == [
            "Item 1A. Risk Factors",
            "Competition is intense and our filings say so $5.",
            "Segment 2026 2025\nData Center 8,546 4,341",
            "quoted code text",
        ]

    def test_html_tags_and_entities(self) -> None:
        raw = "<p>Revenue &amp; margin grew&#8212;strongly.</p><p>Second&nbsp;para.</p>"
        assert normalize_text(raw) == "Revenue & margin grew - strongly.\n\nSecond para."

    def test_whitespace_collapsed_and_paragraph_breaks_kept(self) -> None:
        raw = "  First   line\twith   gaps  \n\n\n\n\nSecond paragraph  \n  continues here  "
        assert normalize_text(raw) == "First line with gaps\n\nSecond paragraph\ncontinues here"

    def test_sentence_broken_by_page_break_is_rejoined(self) -> None:
        raw = (
            "In February 2026, the U.S. government granted us some export licenses authorizing "
            "us to\n\n27\n\nship our products to certain China-based customers."
        )
        assert normalize_text(raw) == (
            "In February 2026, the U.S. government granted us some export licenses authorizing "
            "us to ship our products to certain China-based customers."
        )

    def test_list_items_ending_with_and_are_not_joined(self) -> None:
        raw = (
            "\u2022provide our beverages in a range of packaging sizes, including small sizes; and"
            "\n\n\u2022market responsibly, including no advertising targeted to children."
        )
        assert normalize_text(raw).count("\n\n") == 1

    def test_bullet_glyphs_become_dashes(self) -> None:
        raw = "\u2022CPUs and GPUs for data centers;\n\n\uf0b7 embedded processors."
        assert normalize_text(raw) == "- CPUs and GPUs for data centers;\n\n- embedded processors."

    def test_empty_and_idempotent(self) -> None:
        assert normalize_text("") == ""
        once = normalize_text(RF_OLD + "\n\n" + SEGMENT_TABLE)
        assert normalize_text(once) == once


# ---------------------------------------------------------------------------
# split_paragraphs / is_boilerplate
# ---------------------------------------------------------------------------


class TestParagraphs:
    def test_headings_page_numbers_and_tables_filtered(self) -> None:
        paragraphs = split_paragraphs(RF_OLD + "\n\n" + SEGMENT_TABLE)
        assert paragraphs == [CUSTOMER_TITLE, CUSTOMER_OLD, EXPORT_OLD, DEBT, SUPPLY, PANDEMIC]

    @pytest.mark.parametrize(
        "paragraph",
        [
            "",
            "Risk Factors Summary",
            "ITEM 2. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF "
            "OPERATIONS",
            "Item 1A. Risk Factors.",
            "Risks Related to Our Business, Our Industry and the Global Economic Environment "
            "Including Geopolitical Conflicts",
            "None.",
            "Not applicable.",
            "27",
            "Table of Contents",
            "Total net revenue $ 13,377 $ 9,246 $ 35,166 $ 24,369",
            "Gross margin 54 % 52 % 54 % 47 %",
            "$24.1 Q4 2024 Cash and cash equivalents balance",
            "See Note 5 - Debt.",
            "Refer to Part II, Item 1A of our 2025 Form 10-K for a discussion of these risks.",
            "For additional information, see Note 12 to the Condensed Consolidated Financial "
            "Statements.",
            "See Note 19 to the Consolidated Financial Statements included in Item 8 of this "
            "report for further information regarding legal proceedings and related matters.",
            "Information about legal proceedings is included in Note 14.",
            SAFE_HARBOR,
            "AMD, the AMD Arrow logo, EPYC and combinations thereof are trademarks of Advanced "
            "Micro Devices, Inc. Other names are for informational purposes only and may be "
            "trademarks of their respective owners.",
        ],
    )
    def test_is_boilerplate_true(self, paragraph: str) -> None:
        assert is_boilerplate(paragraph)

    @pytest.mark.parametrize(
        "paragraph",
        [
            CUSTOMER_TITLE,
            CUSTOMER_OLD,
            INVESTIGATION,
            "Net revenue for the three months ended September 26, 2026 was $13.4 billion, a 45% "
            "increase compared to the prior year period.",
            "There have been no material changes to the risk factors disclosed in our Annual "
            "Report on Form 10-K for the fiscal year ended December 27, 2025.",
            "See our discussion of competition below, because our competitors have greater "
            "resources. We may lose market share. Our margins could decline as a result.",
        ],
    )
    def test_is_boilerplate_false(self, paragraph: str) -> None:
        assert not is_boilerplate(paragraph)

    def test_single_newline_paragraphs_are_split(self) -> None:
        text = f"{CUSTOMER_OLD}\n{DEBT}\n{SUPPLY}"
        assert split_paragraphs(text) == [CUSTOMER_OLD, DEBT, SUPPLY]

    def test_hard_wrapped_prose_is_joined(self) -> None:
        wrapped = (
            "Our indebtedness could adversely affect our financial position and prevent\n"
            "us from fulfilling our debt obligations. The agreements governing our notes\n"
            "and our revolving credit facility impose restrictions on us and require us to\n"
            "comply with certain financial covenants, which may limit our flexibility in\n"
            "operating our business."
        )
        assert split_paragraphs(wrapped) == [DEBT]

    def test_heading_line_inside_block_is_separated(self) -> None:
        text = f"Data Center\n{CUSTOMER_OLD}"
        assert split_paragraphs(text) == [CUSTOMER_OLD]

    def test_text_table_rows_with_column_gaps_are_not_merged(self) -> None:
        table = (
            "TREMFYA (guselkumab)  Treatment of patients with moderately to severely active "
            "ulcerative colitis in adults  Approved  Filed\n"
            "AKEEGA (niraparib and abiraterone)  Treatment of patients with metastatic "
            "castration-sensitive prostate cancer  Approved  Filed"
        )
        paragraphs = split_paragraphs(table)
        assert len(paragraphs) == 2
        assert paragraphs[0].startswith("TREMFYA")

    def test_bullets_are_stripped_and_kept_separate(self) -> None:
        text = (
            "\u2022CPUs, APUs, chipsets for desktops and notebooks, discrete GPUs and semi-custom "
            "SoC products; and\n\n\u2022embedded CPUs, APUs, FPGAs and adaptive SoC products."
        )
        assert split_paragraphs(text) == [
            "CPUs, APUs, chipsets for desktops and notebooks, discrete GPUs and semi-custom SoC "
            "products; and",
            "embedded CPUs, APUs, FPGAs and adaptive SoC products.",
        ]

    def test_empty_input(self) -> None:
        assert split_paragraphs("") == []
        assert split_paragraphs("\n\n  \n") == []


# ---------------------------------------------------------------------------
# similarity
# ---------------------------------------------------------------------------


class TestSimilarity:
    def test_identical_and_case_insensitive(self) -> None:
        assert similarity(DEBT, DEBT) == 1.0
        assert similarity(DEBT, DEBT.upper()) == 1.0

    def test_documented_formula(self) -> None:
        a = "Our revenue increased due to strong demand for data center products."
        b = "Our revenue decreased due to weak demand for client products."
        ta = de._tokens(a)
        tb = de._tokens(b)
        jaccard = de._jaccard(de._content_set(ta), de._content_set(tb))
        ratio = difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()
        assert similarity(a, b) == pytest.approx(0.5 * jaccard + 0.5 * ratio)

    def test_bounds_symmetry_and_ordering(self) -> None:
        unrelated = similarity(DEBT, PANDEMIC)
        related = similarity(CUSTOMER_OLD, CUSTOMER_NEW)
        assert 0.0 <= unrelated < MODIFIED_MIN_SIMILARITY
        assert MODIFIED_MIN_SIMILARITY <= related <= MODIFIED_MAX_SIMILARITY
        assert similarity(CUSTOMER_NEW, CUSTOMER_OLD) == pytest.approx(related)
        assert similarity(EXPORT_OLD, EXPORT_TRIVIAL) > MODIFIED_MAX_SIMILARITY

    def test_empty_inputs(self) -> None:
        assert similarity("", "") == 1.0
        assert similarity("", DEBT) == 0.0
        assert similarity("---", "...") == 0.0


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------


class TestRadar:
    def test_default_radar_covers_exact_topics_in_order(self) -> None:
        assert tuple(DEFAULT_RADAR) == DEFAULT_RADAR_TOPICS
        assert de.radar_topics() == list(DEFAULT_RADAR_TOPICS)

    @pytest.mark.parametrize(
        "text",
        [
            "Our AI accelerators ramped.",
            "We launched AI-driven products (AI).",
            "Demand for generative AI infrastructure grew.",
            "Investments in artificial intelligence increased.",
            "We use machine learning models.",
            "Our GenAI roadmap expanded.",
        ],
    )
    def test_ai_matches(self, text: str) -> None:
        assert "AI" in tag_topics(text)

    @pytest.mark.parametrize(
        "text",
        [
            "Management said that we maintain adequate controls.",
            "The Ai assistant and the ai team were reorganized.",
            "We rely on paid email campaigns.",
        ],
    )
    def test_ai_is_case_sensitive_whole_word(self, text: str) -> None:
        assert "AI" not in tag_topics(text)

    def test_rpo_case_sensitive_and_phrase(self) -> None:
        assert "RPO" in tag_topics("Commercial RPO increased 73%.")
        assert "RPO" in tag_topics("Total RPOs were $677 billion.")
        assert "RPO" in tag_topics("Remaining performance obligations were $677 billion.")
        assert "RPO" in tag_topics("Our remaining performance obligation grew.")
        assert "RPO" not in tag_topics("The rpo and Rpo fields were updated; corporate filings.")

    @pytest.mark.parametrize(
        ("text", "topic"),
        [
            ("One customer accounted for 14% of net revenue.", "customer concentration"),
            ("A small number of customers accounted for most sales.", "customer concentration"),
            ("Customer concentration remains elevated.", "customer concentration"),
            ("We depend on significant customers.", "customer concentration"),
            ("Concentration of our largest customers increased.", "customer concentration"),
            (
                "Substantial doubt about our ability to continue as a going concern.",
                "going concern",
            ),
            ("We identified a material weakness in internal control.", "material weakness"),
            ("Capital expenditures were $2.1 billion.", "capex"),
            ("We increased capex and capital spending.", "capex"),
            ("We are party to legal proceedings and lawsuits.", "litigation"),
            ("We received a subpoena from the SEC.", "investigation"),
            ("Macroeconomic conditions weakened.", "macro"),
            ("We implemented price increases.", "pricing"),
            ("Price reductions by competitors hurt us.", "pricing"),
            ("Our competitors are larger.", "competition"),
            ("New tariffs were imposed.", "tariff"),
            ("We raised our full-year guidance.", "guidance"),
            ("Our outlook for the fourth quarter is cautious.", "outlook"),
            ("We recorded a goodwill impairment charge.", "impairment"),
            ("The credit agreement contains financial covenants.", "covenant"),
            ("Our backlog increased.", "backlog"),
            ("We approved a restructuring plan.", "restructuring"),
            ("Our liquidity remains strong.", "liquidity"),
            ("Gross margins expanded.", "margin"),
        ],
    )
    def test_default_topic_patterns(self, text: str, topic: str) -> None:
        assert topic in tag_topics(text)

    def test_accounting_guidance_is_not_company_guidance(self) -> None:
        assert "guidance" not in tag_topics("We adopted the new accounting guidance in 2026.")

    def test_topics_returned_in_radar_order(self) -> None:
        text = "The investigation, tariffs, litigation and AI capex all matter."
        topics = tag_topics(text)
        assert topics == [t for t in DEFAULT_RADAR_TOPICS if t in topics]
        assert topics == ["tariff", "litigation", "investigation", "AI", "capex"]

    def test_custom_radar(self) -> None:
        radar = {"export controls": [r"\bexport controls?\b", r"\blicen[cs]e requirements?\b"]}
        assert tag_topics(EXPORT_OLD, radar) == []
        assert tag_topics("New export controls apply.", radar) == ["export controls"]
        assert tag_topics("", radar) == []

    def test_radar_from_keywords(self) -> None:
        radar = radar_from_keywords(["tariff", "GPU", "supply  chain", "C++", "tariff"])
        assert list(radar) == ["tariff", "GPU", "supply chain", "C++"]
        assert tag_topics("Tariffs rose.", radar) == ["tariff"]
        assert tag_topics("Our GPUs shipped.", radar) == ["GPU"]
        assert tag_topics("our gpu shipped", radar) == []  # acronyms are case-sensitive
        assert tag_topics("Supply\nchain issues.", radar) == ["supply chain"]
        assert tag_topics("Written in C++.", radar) == ["C++"]
        assert tag_topics("Tariffing is not a word we use.", radar) == []

    @pytest.mark.parametrize("bad", ["tariff", [], [""], ["ok", 3], None])
    def test_radar_from_keywords_rejects_bad_input(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            radar_from_keywords(bad)

    @pytest.mark.parametrize(
        "bad",
        [
            {},
            {"topic": "single string"},
            {"topic": []},
            {"topic": ["(unclosed"]},
            {"": ["x"]},
            {"topic": [""]},
            ["not", "a", "mapping"],
        ],
    )
    def test_invalid_radar_raises(self, bad: Any) -> None:
        with pytest.raises(ValueError):
            tag_topics("text", bad)

    def test_load_radar_object(self, tmp_path) -> None:
        path = tmp_path / "radar.json"
        path.write_text(json.dumps({"export controls": [r"\bexport controls?\b"]}))
        radar = load_radar(path)
        assert tag_topics("Export controls tightened.", radar) == ["export controls"]

    def test_load_radar_keyword_list(self, tmp_path) -> None:
        path = tmp_path / "radar.json"
        path.write_text(json.dumps(["inventory", "HBM"]))
        assert tag_topics("HBM inventory rose.", load_radar(str(path))) == ["inventory", "HBM"]

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("{not json", "not valid JSON"),
            ('"just a string"', "expected a JSON object"),
            ('{"topic": "regex"}', "expected a JSON list"),
            ('{"topic": ["(bad"]}', "invalid regex"),
            ("[]", "at least one keyword"),
            ('{"topic": [1]}', "non-empty string"),
        ],
    )
    def test_load_radar_errors(self, tmp_path, content: str, message: str) -> None:
        path = tmp_path / "radar.json"
        path.write_text(content)
        with pytest.raises(ValueError, match=message):
            load_radar(path)

    def test_load_radar_missing_file(self, tmp_path) -> None:
        with pytest.raises(ValueError, match="cannot read radar file"):
            load_radar(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# diff_section
# ---------------------------------------------------------------------------


class TestDiffSection:
    def test_classification_end_to_end(self) -> None:
        diffs = diff_section(SECTION_RISK_FACTORS, RF_OLD, RF_NEW)
        assert {d.change_type for d in diffs} == {"added", "removed", "modified"}
        added = _by_type(diffs, "added")
        removed = _by_type(diffs, "removed")
        modified = _by_type(diffs, "modified")

        assert [d.new_text for d in added] == [INVESTIGATION]
        assert added[0].old_text is None and added[0].old_index is None
        assert added[0].new_index == 4
        assert added[0].similarity_score == 0.0
        assert added[0].flagged_topics == ["litigation", "investigation"]

        assert [d.old_text for d in removed] == [PANDEMIC]
        assert removed[0].old_index == 5 and removed[0].new_index is None

        assert len(modified) == 1
        mod = modified[0]
        assert (mod.old_text, mod.new_text) == (CUSTOMER_OLD, CUSTOMER_NEW)
        assert (mod.old_index, mod.new_index) == (1, 1)
        assert MODIFIED_MIN_SIMILARITY <= mod.similarity_score <= MODIFIED_MAX_SIMILARITY
        assert "customer concentration" in mod.flagged_topics
        assert all(d.section_name == SECTION_RISK_FACTORS for d in diffs)
        assert all(d.materiality_score > 0 for d in diffs)

    def test_trivial_edit_and_moved_paragraph_not_reported(self) -> None:
        diffs = diff_section(SECTION_RISK_FACTORS, RF_OLD, RF_NEW)
        texts = {d.new_text for d in diffs} | {d.old_text for d in diffs}
        assert EXPORT_TRIVIAL not in texts and EXPORT_OLD not in texts
        assert DEBT not in texts

    def test_identical_sections_have_no_diffs(self) -> None:
        assert diff_section(SECTION_MDNA, RF_OLD, RF_OLD) == []
        reordered = _section(PANDEMIC, SUPPLY, DEBT, EXPORT_OLD, CUSTOMER_OLD, CUSTOMER_TITLE)
        assert diff_section(SECTION_RISK_FACTORS, RF_OLD, reordered) == []

    def test_low_similarity_rewrite_is_removed_plus_added(self) -> None:
        assert similarity(PANDEMIC, INVESTIGATION) < MODIFIED_MIN_SIMILARITY
        diffs = diff_section(
            SECTION_RISK_FACTORS, _section(DEBT, PANDEMIC), _section(DEBT, INVESTIGATION)
        )
        assert sorted(d.change_type for d in diffs) == ["added", "removed"]

    def test_period_date_rollover_is_not_a_change(self) -> None:
        old = (
            "As of June 27, 2026, we were in compliance with all covenants under our revolving "
            "credit facility for the six months ended June 27, 2026."
        )
        new = (
            "As of September 26, 2026, we were in compliance with all covenants under our "
            "revolving credit facility for the nine months ended September 26, 2026."
        )
        assert diff_section(SECTION_MDNA, old, new) == []

    def test_year_change_is_kept(self) -> None:
        old = "We expect the acquisition of ZT Systems to close in the first half of 2026."
        new = "We expect the acquisition of ZT Systems to close in the first half of 2027."
        diffs = diff_section(SECTION_MDNA, old, new)
        assert [d.change_type for d in diffs] == ["modified"]

    def test_exact_split_and_merge_are_unchanged(self) -> None:
        merged = f"{DEBT} {SUPPLY}"
        assert diff_section(SECTION_RISK_FACTORS, merged, _section(DEBT, SUPPLY)) == []
        assert diff_section(SECTION_RISK_FACTORS, _section(DEBT, SUPPLY), merged) == []

    def test_split_with_edit_reports_sentence_window(self) -> None:
        old = f"{EXPORT_OLD} {SUPPLY}"
        edited_supply = SUPPLY.replace(
            "If these manufacturers are unable to provide sufficient wafers, substrates and "
            "assembly capacity on a timely basis, our ability to meet customer demand could be "
            "impaired and",
            "If our foundry partners prioritize competitors or cannot expand advanced packaging "
            "capacity, our ability to meet customer demand could be impaired, we may pay "
            "significant premiums for capacity and",
        )
        assert edited_supply != SUPPLY
        diffs = diff_section(SECTION_RISK_FACTORS, old, _section(EXPORT_OLD, edited_supply))
        assert len(diffs) == 1
        (diff,) = diffs
        assert diff.change_type == "modified"
        assert diff.old_text == SUPPLY  # only the matching sentences of the long old paragraph
        assert diff.new_text == edited_supply
        assert (diff.old_index, diff.new_index) == (0, 1)

    def test_split_fragment_contained_verbatim_not_added(self) -> None:
        old = f"{CUSTOMER_OLD} {DEBT}"
        new = _section(CUSTOMER_NEW + " " + DEBT, DEBT)
        assert not _by_type(diff_section(SECTION_RISK_FACTORS, old, new), "added")

    def test_document_order(self) -> None:
        diffs = diff_section(SECTION_RISK_FACTORS, RF_OLD, RF_NEW)
        assert [d.change_type for d in diffs] == ["modified", "added", "removed"]

    def test_empty_sides(self) -> None:
        assert diff_section(SECTION_MDNA, "", "") == []
        added = diff_section(SECTION_MDNA, "", _section(DEBT, SUPPLY))
        assert [d.change_type for d in added] == ["added", "added"]
        removed = diff_section(SECTION_MDNA, _section(DEBT, SUPPLY), "")
        assert [d.change_type for d in removed] == ["removed", "removed"]

    def test_long_paragraphs_are_clipped_but_scored_on_full_text(self) -> None:
        long_para = " ".join([INVESTIGATION] * 8)
        assert len(long_para) > MAX_PARAGRAPH_CHARS
        (diff,) = diff_section(SECTION_RISK_FACTORS, "", long_para)
        assert diff.truncated is True
        assert diff.new_text is not None
        assert len(diff.new_text) <= MAX_PARAGRAPH_CHARS
        assert diff.new_text.endswith(" ...")
        assert long_para.startswith(diff.new_text[: -len(" ...")])
        (short,) = diff_section(SECTION_RISK_FACTORS, "", INVESTIGATION)
        assert short.truncated is False
        assert diff.materiality_score >= short.materiality_score

    def test_clip_cuts_at_word_boundary(self) -> None:
        text = "word " * 500
        clipped, truncated = de._clip(text.strip(), limit=50)
        assert truncated and clipped == "word word word word word word word word word ..."
        assert de._clip("short text", limit=50) == ("short text", False)

    def test_custom_radar_flags(self) -> None:
        radar = {"export controls": [r"\bexport\b"]}
        diffs = diff_section(SECTION_RISK_FACTORS, PANDEMIC, EXPORT_OLD, radar=radar)
        assert [d.flagged_topics for d in diffs] == [["export controls"], []]

    def test_modified_topics_are_union_of_both_texts(self) -> None:
        old = "Our backlog grew as demand improved across our data center and embedded markets."
        new = "Our backlog grew as tariffs pulled demand forward across our data center markets."
        (diff,) = diff_section(SECTION_MDNA, old, new)
        assert diff.change_type == "modified"
        assert diff.flagged_topics == ["tariff", "backlog"]

    def test_deterministic(self) -> None:
        first = [d.model_dump() for d in diff_section(SECTION_RISK_FACTORS, RF_OLD, RF_NEW)]
        second = [d.model_dump() for d in diff_section(SECTION_RISK_FACTORS, RF_OLD, RF_NEW)]
        assert first == second

    def test_performance_300_vs_300_paragraphs(self) -> None:
        vocab_text = (
            "our business financial condition results operations could be adversely affected "
            "by changes in demand for products customers suppliers manufacturing capacity export "
            "controls government regulations competition pricing margins inventory supply chain "
            "semiconductor data center revenue growth investments technology intellectual "
            "property litigation cybersecurity incidents interest rates foreign currency tax laws "
            "acquisitions integration personnel retention indebtedness liquidity credit facility "
            "covenants stock price volatility"
        )
        vocab = vocab_text.split()
        rng = random.Random(20261210)

        def paragraph() -> str:
            words = [rng.choice(vocab) for _ in range(rng.randint(60, 160))]
            return " ".join(words).capitalize() + "."

        old = [paragraph() for _ in range(300)]
        new: list[str] = []
        for i, para in enumerate(old):
            if i % 3 == 0:
                new.append(para)  # unchanged (shuffled below)
            elif i % 3 == 1:
                words = para.split()
                for k in range(0, len(words), 9):
                    words[k] = rng.choice(vocab)
                new.append(" ".join(words))  # edited
            else:
                new.append(paragraph())  # replaced
        rng.shuffle(new)

        start = time.perf_counter()
        diffs = diff_section(SECTION_RISK_FACTORS, _section(*old), _section(*new))
        elapsed = time.perf_counter() - start
        assert elapsed < 10.0, f"diff took {elapsed:.1f}s"
        assert 100 <= len(diffs) <= 400
        assert len({(d.old_index, d.new_index, d.change_type) for d in diffs}) == len(diffs)


# ---------------------------------------------------------------------------
# Materiality & ranking
# ---------------------------------------------------------------------------


class TestMateriality:
    def test_added_outranks_near_trivial_modification(self) -> None:
        added = materiality_score(
            "added", SECTION_MDNA, similarity_score=0.0, topics=[], word_count=150
        )
        modified = materiality_score(
            "modified", SECTION_MDNA, similarity_score=0.9, topics=[], word_count=150
        )
        assert added == pytest.approx(1.0)
        assert modified < added

    def test_modification_scales_with_change(self) -> None:
        def score(sim: float) -> float:
            return materiality_score(
                "modified", SECTION_MDNA, similarity_score=sim, topics=[], word_count=150
            )

        assert score(0.4) > score(0.6) > score(0.9) > 0

    def test_topics_section_and_length_weights(self) -> None:
        base = {"similarity_score": 0.0, "word_count": 150}
        plain = materiality_score("removed", SECTION_MDNA, topics=[], **base)
        hot = materiality_score("removed", SECTION_MDNA, topics=["going concern"], **base)
        mild = materiality_score("removed", SECTION_MDNA, topics=["margin"], **base)
        assert hot > mild > plain
        rf = materiality_score("removed", SECTION_RISK_FACTORS, topics=[], **base)
        assert rf > plain
        short = materiality_score(
            "removed", SECTION_MDNA, similarity_score=0.0, topics=[], word_count=10
        )
        assert short < plain
        huge = materiality_score(
            "removed", SECTION_MDNA, similarity_score=0.0, topics=[], word_count=10_000
        )
        assert huge == plain  # capped length factor

    def test_topic_bonus_is_capped(self) -> None:
        many = materiality_score(
            "added",
            SECTION_MDNA,
            similarity_score=0.0,
            topics=list(DEFAULT_RADAR_TOPICS),
            word_count=150,
        )
        assert many == pytest.approx(1.0 + de.TOPIC_BONUS_CAP)

    def test_numeric_only_changes_are_discounted(self) -> None:
        kwargs = {"similarity_score": 0.7, "topics": [], "word_count": 150}
        text_change = materiality_score("modified", SECTION_MDNA, **kwargs)
        numbers_only = materiality_score("modified", SECTION_MDNA, numeric_share=1.0, **kwargs)
        assert numbers_only == pytest.approx(text_change * de.NUMERIC_ONLY_FACTOR, abs=1e-4)

    def test_numeric_share(self) -> None:
        old = "Net revenue was $13.4 billion, an increase of 45%, driven by data center demand."
        new = "Net revenue was $9.2 billion, an increase of 31%, driven by data center demand."
        assert de._numeric_share(old, new) == 1.0
        assert de._numeric_share(old, old.replace("data center", "client")) == 0.0


class TestRankAndCap:
    def test_sorted_desc_and_capped(self) -> None:
        diffs = [_diff(score=s, new_index=i) for i, s in enumerate([0.5, 2.0, 1.0, 3.0])]
        ranked = rank_and_cap(diffs, 3)
        assert [d.materiality_score for d in ranked] == [3.0, 2.0, 1.0]

    def test_deterministic_tie_break(self) -> None:
        diffs = [
            _diff(section=SECTION_MDNA, change="added", new_index=0),
            _diff(section=SECTION_RISK_FACTORS, change="modified", old_index=3, new_index=3),
            _diff(section=SECTION_RISK_FACTORS, change="removed", old_index=1, new_index=None),
            _diff(section=SECTION_RISK_FACTORS, change="added", new_index=7),
            _diff(section=SECTION_RISK_FACTORS, change="added", new_index=2),
        ]
        expected = [
            (SECTION_RISK_FACTORS, "added", 2),
            (SECTION_RISK_FACTORS, "added", 7),
            (SECTION_RISK_FACTORS, "removed", None),
            (SECTION_RISK_FACTORS, "modified", 3),
            (SECTION_MDNA, "added", 0),
        ]
        for order in (diffs, diffs[::-1]):
            ranked = rank_and_cap(order, 10)
            assert [(d.section_name, d.change_type, d.new_index) for d in ranked] == expected

    def test_cap_edges(self) -> None:
        diffs = [_diff(score=1.0, new_index=i) for i in range(5)]
        assert rank_and_cap(diffs, 0) == []
        assert len(rank_and_cap(diffs)) == 5
        assert len(rank_and_cap([_diff(new_index=i) for i in range(60)])) == DEFAULT_MAX_DIFFS
        with pytest.raises(ValueError):
            rank_and_cap(diffs, -1)


# ---------------------------------------------------------------------------
# build_filing_diff
# ---------------------------------------------------------------------------


def _filing_sections(
    sections: dict[str, str], *, accession: str, form: str = "10-Q"
) -> FilingSections:
    return FilingSections(
        filing=make_filing_ref(form=form, accession_number=accession), sections=sections
    )


CURRENT_ACC = "0001234567-26-000191"
PRIOR_ACC = "0001234567-26-000123"
MDNA_OLD = _section(
    "ITEM 2. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",
    SAFE_HARBOR,
    "Gross margin for the six months ended June 27, 2026 was 52%, primarily driven by a "
    "favorable product mix, including higher data center revenue.",
    SEGMENT_TABLE,
    "We believe our cash, cash equivalents and cash flows from operations will be sufficient "
    "to fund operations and capital expenditures over the next 12 months.",
)
MDNA_NEW = _section(
    "ITEM 2. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS",
    SAFE_HARBOR,
    "Gross margin for the nine months ended September 26, 2026 was 54%, primarily driven by a "
    "favorable product mix, partially offset by inventory charges related to export "
    "restrictions and an impairment of acquired intangibles.",
    SEGMENT_TABLE,
    "We believe our cash, cash equivalents and cash flows from operations will be sufficient "
    "to fund operations and capital expenditures over the next 12 months.",
    "In August 2026, we issued $4.75 billion of senior notes. The indenture contains covenants "
    "that limit our ability to incur liens, and our liquidity could be reduced if we breach "
    "them.",
)


class TestBuildFilingDiff:
    def test_full_result(self) -> None:
        current = _filing_sections(
            {SECTION_RISK_FACTORS: RF_NEW, SECTION_MDNA: MDNA_NEW}, accession=CURRENT_ACC
        )
        prior = _filing_sections(
            {SECTION_RISK_FACTORS: RF_OLD, SECTION_MDNA: MDNA_OLD}, accession=PRIOR_ACC
        )
        result = build_filing_diff(
            current,
            prior,
            comparison="year_over_year",
            earnings_release_text="AMD reports record revenue.",
            transcript_text="Operator: good afternoon.",
        )
        assert result.comparison == "year_over_year"
        assert result.current_filing.accession_number == CURRENT_ACC
        assert result.prior_filing is not None
        assert result.prior_filing.accession_number == PRIOR_ACC
        assert result.sections_compared == [SECTION_RISK_FACTORS, SECTION_MDNA]
        assert result.sections_missing == []
        assert result.warnings == []
        assert result.earnings_release_8k_text == "AMD reports record revenue."
        assert result.transcript_text == "Operator: good afternoon."

        assert result.diff_counts == {"added": 2, "removed": 1, "modified": 2}
        assert result.total_diffs_before_cap == 5 == len(result.diffs)
        assert list(result.topic_counts) == list(DEFAULT_RADAR_TOPICS)
        assert result.topic_counts["investigation"] == 1
        assert result.topic_counts["covenant"] == 1
        assert result.topic_counts["going concern"] == 0
        scores = [d.materiality_score for d in result.diffs]
        assert scores == sorted(scores, reverse=True)
        json.loads(result.model_dump_json())  # serializable, no NaN

    def test_cap_keeps_counts_uncapped(self) -> None:
        current = _filing_sections({SECTION_RISK_FACTORS: RF_NEW}, accession=CURRENT_ACC)
        prior = _filing_sections({SECTION_RISK_FACTORS: RF_OLD}, accession=PRIOR_ACC)
        full = build_filing_diff(current, prior)
        capped = build_filing_diff(current, prior, max_diffs=1)
        assert capped.total_diffs_before_cap == full.total_diffs_before_cap == 3
        assert capped.diff_counts == full.diff_counts
        assert capped.topic_counts == full.topic_counts
        assert capped.diffs == full.diffs[:1]

    def test_missing_sections_recorded_with_warnings(self) -> None:
        current = _filing_sections({SECTION_RISK_FACTORS: RF_NEW}, accession=CURRENT_ACC)
        prior = _filing_sections(
            {SECTION_RISK_FACTORS: RF_OLD, SECTION_MDNA: MDNA_OLD}, accession=PRIOR_ACC
        )
        result = build_filing_diff(current, prior)
        assert result.sections_compared == [SECTION_RISK_FACTORS]
        assert result.sections_missing == [SECTION_MDNA]
        assert [(w.source, w.code) for w in result.warnings] == [("diff_engine", "section_missing")]
        assert CURRENT_ACC in result.warnings[0].message
        assert "current filing" in result.warnings[0].message

        neither = build_filing_diff(
            _filing_sections({}, accession=CURRENT_ACC),
            _filing_sections({SECTION_MDNA: "   "}, accession=PRIOR_ACC),
        )
        assert neither.sections_missing == [SECTION_RISK_FACTORS, SECTION_MDNA]
        assert len(neither.warnings) == 2
        assert neither.diff_counts == {"added": 0, "removed": 0, "modified": 0}
        assert set(neither.topic_counts.values()) == {0}

    def test_no_prior_filing(self) -> None:
        current = _filing_sections({SECTION_RISK_FACTORS: RF_NEW}, accession=CURRENT_ACC)
        result = build_filing_diff(current, None, transcript_text="call text")
        assert result.prior_filing is None
        assert result.diffs == []
        assert result.total_diffs_before_cap == 0
        assert result.sections_compared == []
        assert result.sections_missing == [SECTION_RISK_FACTORS, SECTION_MDNA]
        assert [w.code for w in result.warnings] == ["no_prior_filing"]
        assert result.warnings[0].source == "diff_engine"
        assert result.diff_counts == {"added": 0, "removed": 0, "modified": 0}
        assert result.topic_counts == dict.fromkeys(DEFAULT_RADAR_TOPICS, 0)
        assert result.transcript_text == "call text"

    def test_custom_radar_topic_counts(self) -> None:
        current = _filing_sections({SECTION_RISK_FACTORS: RF_NEW}, accession=CURRENT_ACC)
        prior = _filing_sections({SECTION_RISK_FACTORS: RF_OLD}, accession=PRIOR_ACC)
        radar = radar_from_keywords(["subpoena", "pandemic", "HBM"])
        result = build_filing_diff(current, prior, radar=radar)
        assert result.topic_counts == {"subpoena": 1, "pandemic": 1, "HBM": 0}

    def test_size_mismatch_warning(self) -> None:
        many = _section(
            *[f"{SUPPLY[:-1]} in region number {i} of our operations." for i in range(25)]
        )
        stub = (
            "There have been no material changes to the risk factors disclosed in Part I, Item 1A "
            "of our Annual Report on Form 10-K for the fiscal year ended December 27, 2025."
        )
        result = build_filing_diff(
            _filing_sections({SECTION_RISK_FACTORS: stub}, accession=CURRENT_ACC),
            _filing_sections({SECTION_RISK_FACTORS: many}, accession=PRIOR_ACC),
        )
        assert "section_size_mismatch" in [w.code for w in result.warnings]

    def test_section_failure_degrades_to_warning(self, monkeypatch) -> None:
        def boom(*args: Any, **kwargs: Any) -> list[ParagraphDiff]:
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(de, "_diff_paragraphs", boom)
        result = build_filing_diff(
            _filing_sections({SECTION_RISK_FACTORS: RF_NEW}, accession=CURRENT_ACC),
            _filing_sections({SECTION_RISK_FACTORS: RF_OLD}, accession=PRIOR_ACC),
        )
        assert result.diffs == []
        assert result.sections_compared == [SECTION_RISK_FACTORS]
        assert "section_diff_failed" in [w.code for w in result.warnings]

    def test_invalid_arguments(self) -> None:
        current = _filing_sections({}, accession=CURRENT_ACC)
        with pytest.raises(ValueError):
            build_filing_diff(current, None, max_diffs=-1)
        with pytest.raises(ValueError):
            build_filing_diff(current, None, radar={"topic": "not-a-list"})


# ---------------------------------------------------------------------------
# extract_sections (duck-typed fakes of edgartools TenK / TenQ)
# ---------------------------------------------------------------------------

TENQ_RF = "ITEM 1A. RISK FACTORS\n\n" + _section(CUSTOMER_TITLE, CUSTOMER_NEW, INVESTIGATION)
TENQ_MDNA = "ITEM 2. MANAGEMENT'S DISCUSSION AND ANALYSIS\n\n" + _section(
    "Net revenue for the three months ended September 26, 2026 was $13.4 billion, a 45% "
    "increase compared to the prior year period."
)
FIN_STATEMENTS = "ITEM 1. FINANCIAL STATEMENTS\n\n" + SEGMENT_TABLE
LEGAL = (
    "ITEM 1. LEGAL PROCEEDINGS\n\nFor a discussion of legal proceedings, see Note 14 to the "
    "condensed consolidated financial statements."
)
UNREGISTERED = (
    "ITEM 2. UNREGISTERED SALES OF EQUITY SECURITIES AND USE OF PROCEEDS\n\nThe following "
    "table provides information relating to our repurchases of common stock during the quarter."
)
TENK_RF = "ITEM 1A. RISK FACTORS\n\n" + _section(CUSTOMER_OLD, EXPORT_OLD, DEBT)
TENK_MDNA = "ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS\n\n" + _section(SUPPLY)
TENK_7A = (
    "ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK\n\nWe are exposed to "
    "interest rate and foreign currency risk in the ordinary course of business."
)


class SectionNotFoundError(Exception):
    """Stand-in for ``edgar.exceptions.SectionNotFoundError``."""


class FakeSection:
    def __init__(
        self, text: str | None, part: str | None, item: str | None, *, fail: bool = False
    ) -> None:
        self._text, self.part, self.item, self._fail = text, part, item, fail

    def text(self) -> str | None:
        if self._fail:
            raise RuntimeError("extractor crashed")
        return self._text

    def markdown(self) -> str | None:
        return f"**{self._text}**" if self._text else None


class FakeTenQ:
    """Mimics edgartools ``TenQ``: part-qualified keys and a bare 'Item X' trap."""

    def __init__(self, sections: dict[str, FakeSection], *, part_accessor: bool = True) -> None:
        self.sections = sections
        self.calls: list[str] = []
        if not part_accessor:
            self.get_item_with_part = None  # type: ignore[assignment]

    def get_item_with_part(self, part: str, item: str, markdown: bool = True) -> str | None:
        self.calls.append(f"get_item_with_part({part}, {item})")
        prefix = "part_ii" if part.lower().strip() in {"part ii", "ii"} else "part_i"
        key = f"{prefix}_item_{item.lower().replace('item', '').strip()}"
        section = self.sections.get(key)
        return section.text() if section else None

    def get(self, item: str, default: str | None = None) -> str | None:
        self.calls.append(f"get({item})")
        if item.lower().startswith("item"):  # bare lookups resolve to Part I (the trap)
            return FIN_STATEMENTS
        key = (
            item.lower()
            .replace("part ii, item ", "part_ii_item_")
            .replace("part i, item ", "part_i_item_")
        )
        section = self.sections.get(key)
        return section.text() if section else default


class FakeTenK:
    def __init__(
        self,
        *,
        get: dict[str, Any] | None = None,
        risk_factors: Any = None,
        management_discussion: Any = None,
        sections: dict[str, FakeSection] | None = None,
    ) -> None:
        self._get = get or {}
        self._rf, self._mdna = risk_factors, management_discussion
        self.sections = sections or {}

    def get(self, item: str, default: str | None = None) -> str | None:
        value = self._get.get(item, default)
        if isinstance(value, Exception):
            raise value
        return value

    @property
    def risk_factors(self) -> str | None:
        if isinstance(self._rf, Exception):
            raise self._rf
        return self._rf

    @property
    def management_discussion(self) -> str | None:
        if isinstance(self._mdna, Exception):
            raise self._mdna
        return self._mdna


def _tenq_sections() -> dict[str, FakeSection]:
    return {
        "part_i_item_1": FakeSection(FIN_STATEMENTS, "I", "1"),
        "part_i_item_2": FakeSection(TENQ_MDNA, "I", "2"),
        "part_ii_item_1": FakeSection(LEGAL, "II", "1"),
        "part_ii_item_1a": FakeSection(TENQ_RF, "II", "1A"),
        "part_ii_item_2": FakeSection(UNREGISTERED, "II", "2"),
    }


class TestExtractSections:
    @pytest.mark.parametrize("form", ["10-Q", "10-Q/A"])
    def test_tenq_uses_part_aware_accessor(self, form: str) -> None:
        report = FakeTenQ(_tenq_sections())
        assert extract_sections(report, form) == {
            SECTION_RISK_FACTORS: TENQ_RF,
            SECTION_MDNA: TENQ_MDNA,
        }
        assert "get(Item 1A)" not in report.calls and "get(Item 2)" not in report.calls

    def test_tenq_falls_back_to_sections_scan(self) -> None:
        sections = {
            # TOC-style keys with part attributes, decoys first
            "Item 2 (Part II)": FakeSection(UNREGISTERED, "II", "2"),
            "Item 1": FakeSection(FIN_STATEMENTS, "I", "1"),
            "Item 1A": FakeSection(TENQ_RF, "II", "1A"),
            "Item 2": FakeSection(TENQ_MDNA, "I", "2"),
        }
        report = FakeTenQ(sections, part_accessor=False)
        assert extract_sections(report, "10-Q") == {
            SECTION_RISK_FACTORS: TENQ_RF,
            SECTION_MDNA: TENQ_MDNA,
        }

    def test_tenq_partless_item2_is_never_guessed(self) -> None:
        sections = {"Item 2": FakeSection(UNREGISTERED, None, "2")}
        report = FakeTenQ(sections, part_accessor=False)
        assert extract_sections(report, "10-Q") == {}

    def test_tenq_missing_items_are_omitted(self) -> None:
        sections = _tenq_sections()
        del sections["part_ii_item_1a"]
        sections["part_i_item_2"] = FakeSection("   ", "I", "2")
        assert extract_sections(FakeTenQ(sections), "10-Q") == {}

    def test_toc_fragment_and_wrong_item_rejected(self) -> None:
        sections = _tenq_sections()
        sections["part_ii_item_1a"] = FakeSection("Item 1A. Risk Factors 23", "II", "1A")
        sections["part_i_item_2"] = FakeSection(UNREGISTERED, "I", "2")
        report = FakeTenQ(sections)
        assert extract_sections(report, "10-Q") == {}

    def test_tenk_primary_accessor(self) -> None:
        report = FakeTenK(get={"Item 1A": TENK_RF, "Item 7": TENK_MDNA})
        assert extract_sections(report, "10-K") == {
            SECTION_RISK_FACTORS: TENK_RF,
            SECTION_MDNA: TENK_MDNA,
        }

    def test_tenk_fallbacks_after_exceptions(self) -> None:
        report = FakeTenK(
            get={
                "Item 1A": SectionNotFoundError("no Item 1A"),
                "Item 7": TENK_7A,  # detector bled into the next item: rejected
            },
            risk_factors=TENK_RF,
            management_discussion=RuntimeError("parse failure"),
            sections={
                "part_ii_item_7a": FakeSection(TENK_7A, "II", "7A"),
                "part_ii_item_7": FakeSection(TENK_MDNA, "II", "7"),
            },
        )
        assert extract_sections(report, "10-K/A") == {
            SECTION_RISK_FACTORS: TENK_RF,
            SECTION_MDNA: TENK_MDNA,
        }

    def test_tenk_section_text_failure_uses_markdown(self) -> None:
        class MarkdownOnly(FakeSection):
            def text(self) -> str | None:
                raise RuntimeError("text extractor failed")

        report = FakeTenK(sections={"mda": MarkdownOnly(TENK_MDNA, None, "7")})
        assert extract_sections(report, "10-K") == {SECTION_MDNA: f"**{TENK_MDNA}**"}

    def test_tenk_nothing_found_never_raises(self) -> None:
        report = FakeTenK(
            get={"Item 1A": SectionNotFoundError("x"), "Item 7": SectionNotFoundError("y")},
            risk_factors=RuntimeError("boom"),
            sections={"part_i_item_1a": FakeSection(None, "I", "1A", fail=True)},
        )
        assert extract_sections(report, "10-K") == {}
        assert extract_sections(object(), "10-K") == {}

    @pytest.mark.parametrize("form", ["8-K", "20-F", "S-1", ""])
    def test_unsupported_form(self, form: str) -> None:
        with pytest.raises(ValueError, match="10-K/10-Q"):
            extract_sections(FakeTenK(), form)
