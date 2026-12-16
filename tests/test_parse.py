"""Unit tests for the parsers -- no network, no PDFs on disk.

Each case here is a shape that actually broke during week-1 ingestion, so the
tests double as a record of what the real data looks like.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.health_canada import canonical_section, parse_sections  # noqa: E402
from src.ingest.parse import parse_articleset  # noqa: E402
from src.ingest.pubmed import build_query, filter_corpus, to_frame  # noqa: E402

# --- PubMed XML -------------------------------------------------------------
ARTICLE_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID Version="1">31185157</PMID>
   <Article>
    <Journal>
     <JournalIssue><PubDate><Year>2019</Year></PubDate></JournalIssue>
     <Title>The New England Journal of Medicine</Title>
     <ISOAbbreviation>N Engl J Med</ISOAbbreviation>
    </Journal>
    <ArticleTitle>Oral Semaglutide and Cardiovascular Outcomes<i>in vivo</i>.</ArticleTitle>
    <Abstract>
     <AbstractText Label="BACKGROUND">Safety data are needed.</AbstractText>
     <AbstractText Label="METHODS">We randomly assigned patients to 14 mg<sup>2</sup> daily.</AbstractText>
     <AbstractText Label="COPYRIGHT">Copyright 2019 Society.</AbstractText>
    </Abstract>
    <Language>eng</Language>
    <PublicationTypeList>
     <PublicationType>Randomized Controlled Trial</PublicationType>
    </PublicationTypeList>
   </Article>
   <MeshHeadingList>
    <MeshHeading><DescriptorName>Diabetes Mellitus, Type 2</DescriptorName></MeshHeading>
   </MeshHeadingList>
  </MedlineCitation>
  <PubmedData>
   <ArticleIdList>
    <ArticleId IdType="doi">10.1056/NEJMoa1901118</ArticleId>
   </ArticleIdList>
  </PubmedData>
 </PubmedArticle>
 <PubmedBookArticle>
  <BookDocument><PMID Version="1">99999999</PMID></BookDocument>
 </PubmedBookArticle>
</PubmedArticleSet>
"""


def test_parses_article_and_skips_book():
    records = list(parse_articleset(ARTICLE_XML))
    assert len(records) == 1, "PubmedBookArticle entries must not enter the corpus"
    record = records[0]
    assert record["pmid"] == "31185157"
    assert record["year"] == 2019
    assert record["journal_abbrev"] == "N Engl J Med"
    assert record["mesh_terms"] == ["Diabetes Mellitus, Type 2"]
    assert record["publication_types"] == ["Randomized Controlled Trial"]


def test_keeps_inline_markup_in_title_and_abstract():
    record = next(iter(parse_articleset(ARTICLE_XML)))
    # <i> and <sup> must not truncate the surrounding text.
    assert "in vivo" in record["title"]
    assert "14 mg2 daily" in record["abstract"]


def test_structured_abstract_labels_and_copyright():
    record = next(iter(parse_articleset(ARTICLE_XML)))
    assert record["abstract"].startswith("BACKGROUND: Safety data are needed.")
    assert "METHODS:" in record["abstract"]
    assert "Copyright" not in record["abstract"], "copyright notice pollutes embeddings"


def test_doi_case_is_preserved():
    assert next(iter(parse_articleset(ARTICLE_XML)))["doi"] == "10.1056/NEJMoa1901118"


def test_medline_date_range_year():
    xml = ARTICLE_XML.replace(
        "<PubDate><Year>2019</Year></PubDate>",
        "<PubDate><MedlineDate>1998 Nov-Dec</MedlineDate></PubDate>",
    )
    assert next(iter(parse_articleset(xml)))["year"] == 1998


def test_malformed_xml_is_skipped_not_raised():
    assert list(parse_articleset("<PubmedArticleSet><broken>")) == []


# --- corpus frame -----------------------------------------------------------
def test_to_frame_dedupes_and_types():
    rows = [
        {"pmid": "1", "title": "a", "abstract": "x" * 300, "year": 2010},
        {"pmid": "1", "title": "a", "abstract": "x" * 300, "year": 2010},
        {"pmid": "2", "title": "b", "abstract": "y" * 300, "year": None},
    ]
    df = to_frame(rows)
    assert len(df) == 2
    assert str(df["year"].dtype) == "Int64"
    assert df["year"].isna().sum() == 1
    assert df["mesh_terms"].tolist() == [[], []]


def test_filter_drops_short_abstracts():
    df = to_frame(
        [
            {"pmid": "1", "title": "t", "abstract": "short"},
            {"pmid": "2", "title": "t", "abstract": "x" * 250},
        ]
    )
    assert filter_corpus(df, min_abstract_chars=200)["pmid"].tolist() == ["2"]


def test_build_query_adds_bookshelf_guard_once():
    once = build_query("diabetes[MeSH]")
    assert "NOT pubmedbooks[filter]" in once
    assert build_query(once).count("pubmedbooks") == 1


# --- monograph sections -----------------------------------------------------
def _monograph(headings: list[str], body: str = "Clinical text. " * 40) -> str:
    toc = "\n".join(f"{h} ....................... 4" for h in headings)
    return f"Product Monograph\nTable of Contents\n{toc}\n" + "\n".join(
        f"{h}\n{body}" for h in headings
    )


def test_numbered_template_skips_table_of_contents():
    text = _monograph(["1 INDICATIONS", "2 CONTRAINDICATIONS", "4 DOSAGE AND ADMINISTRATION"])
    sections = parse_sections(text)
    assert [s.number for s in sections] == [1, 2, 4]
    assert [s.canonical for s in sections] == ["indications", "contraindications", "dosage"]


def test_title_case_numbered_template():
    text = _monograph(["1. Indications", "2. Contraindications", "4. Dosage and Administration"])
    assert [s.canonical for s in parse_sections(text)] == [
        "indications",
        "contraindications",
        "dosage",
    ]


def test_legacy_template_without_numbers():
    text = _monograph(["INDICATIONS AND CLINICAL USE", "CONTRAINDICATIONS", "ADVERSE REACTIONS"])
    assert [s.canonical for s in parse_sections(text)] == [
        "indications",
        "contraindications",
        "adverse_reactions",
    ]


def test_cross_reference_in_prose_is_not_a_heading():
    text = (
        "1 INDICATIONS\n" + "Indicated for adults. " * 20 + "\n"
        "2 CONTRAINDICATIONS\n" + "Do not use if hypersensitive. " * 20 + "\n"
        "See 2 CONTRAINDICATIONS\n" + "and more prose here. " * 20
    )
    sections = parse_sections(text)
    assert [s.number for s in sections] == [1, 2], "a back-reference must not open a section"


def test_short_contraindications_survives():
    text = (
        "1 INDICATIONS\n" + "Indicated for adults. " * 30 + "\n"
        "2 CONTRAINDICATIONS\nHypersensitivity to this drug or any ingredient in the formulation.\n"
        "4 DOSAGE AND ADMINISTRATION\n" + "Take once daily. " * 30
    )
    canon = [s.canonical for s in parse_sections(text)]
    assert "contraindications" in canon, "safety sections are short but must be kept"


def test_running_headers_and_page_numbers_are_stripped():
    from src.ingest.health_canada import _strip_running_text

    pages = [
        f"JARDIANCE Product Monograph\nPage {i} of 4\nReal clinical content {i}.\n{i}"
        for i in range(1, 5)
    ]
    cleaned = _strip_running_text(pages)
    assert "JARDIANCE Product Monograph" not in cleaned, "running header must go"
    assert "Page 1 of 4" not in cleaned
    assert "Real clinical content 3." in cleaned, "body text must survive"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("CONTRAINDICATIONS", "contraindications"),
        ("INDICATIONS AND CLINICAL USE", "indications"),
        ("SERIOUS WARNINGS AND PRECAUTIONS BOX", "warnings"),
        ("PRECAUTIONS", "warnings"),
        ("DOSAGE AND ADMINISTRATION", "dosage"),
        ("DOSAGE FORMS, STRENGTHS, COMPOSITION AND PACKAGING", "dosage_forms"),
        ("DETAILED PHARMACOLOGY", "pharmacology"),
        ("PHARMACEUTICAL INFORMATION", "pharmaceutical_info"),
        ("REFERENCES", "other"),
    ],
)
def test_canonical_section_mapping(title: str, expected: str):
    assert canonical_section(title) == expected
