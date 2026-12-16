"""Parse PubMed EFetch XML (``PubmedArticleSet``) into flat records.

One record per article; one article per retrieval chunk (plan section 3.3).
Structured abstracts keep their section labels inline ("BACKGROUND: ...") so the
retriever and the citation verifier both see the same text the reader does.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterator
from xml.etree import ElementTree as ET

log = logging.getLogger(__name__)

# Labels PubMed uses for the structured-abstract section that is just a
# copyright notice; dropping it keeps embeddings clean.
_DROP_LABELS = {"COPYRIGHT", "COPYRIGHT INFORMATION"}
_WS = re.compile(r"\s+")


def _text(node: ET.Element | None) -> str:
    """All descendant text of a node, whitespace-normalised.

    Abstracts contain inline markup (``<i>``, ``<sup>``, ``<b>``); ``itertext``
    keeps that content instead of truncating at the first child element.
    """
    if node is None:
        return ""
    return _WS.sub(" ", "".join(node.itertext())).strip()


def _year(article: ET.Element) -> int | None:
    """Publication year, preferring the article date, then the journal issue."""
    for path in (
        "./MedlineCitation/Article/ArticleDate/Year",
        "./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year",
    ):
        node = article.find(path)
        if node is not None and node.text and node.text.strip().isdigit():
            return int(node.text.strip())
    # MedlineDate holds ranges like "1998 Nov-Dec" or "2000 Spring".
    medline = article.find(
        "./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate"
    )
    if medline is not None and medline.text:
        match = re.search(r"\b(1[89]\d{2}|20\d{2}|21\d{2})\b", medline.text)
        if match:
            return int(match.group(1))
    return None


def _abstract(article: ET.Element) -> str:
    parts: list[str] = []
    for node in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
        body = _text(node)
        if not body:
            continue
        label = (node.get("Label") or node.get("NlmCategory") or "").strip()
        if label.upper() in _DROP_LABELS:
            continue
        parts.append(f"{label.rstrip(':').upper()}: {body}" if label else body)
    return "\n".join(parts)


def _mesh_terms(article: ET.Element) -> list[str]:
    terms: list[str] = []
    for heading in article.findall("./MedlineCitation/MeshHeadingList/MeshHeading"):
        descriptor = _text(heading.find("./DescriptorName"))
        if descriptor:
            terms.append(descriptor)
    return terms


def _doi(article: ET.Element) -> str | None:
    for path in (
        "./PubmedData/ArticleIdList/ArticleId[@IdType='doi']",
        "./MedlineCitation/Article/ELocationID[@EIdType='doi']",
    ):
        node = article.find(path)
        if node is not None and node.text:
            # DOIs are case-insensitive but case matters for display.
            return node.text.strip()
    return None


def parse_article(article: ET.Element) -> dict[str, Any] | None:
    """Flatten one ``<PubmedArticle>``; returns None if it has no PMID."""
    pmid_node = article.find("./MedlineCitation/PMID")
    if pmid_node is None or not (pmid_node.text or "").strip():
        return None
    pmid = pmid_node.text.strip()

    journal = article.find("./MedlineCitation/Article/Journal")
    pub_types = [
        _text(node)
        for node in article.findall(
            "./MedlineCitation/Article/PublicationTypeList/PublicationType"
        )
    ]
    return {
        "pmid": pmid,
        "title": _text(article.find("./MedlineCitation/Article/ArticleTitle")),
        "abstract": _abstract(article),
        "journal": _text(journal.find("./Title")) if journal is not None else "",
        "journal_abbrev": (
            _text(journal.find("./ISOAbbreviation")) if journal is not None else ""
        ),
        "year": _year(article),
        "publication_types": [p for p in pub_types if p],
        "mesh_terms": _mesh_terms(article),
        "doi": _doi(article),
        "language": _text(article.find("./MedlineCitation/Article/Language")),
    }


def parse_articleset(xml: str) -> Iterator[dict[str, Any]]:
    """Yield records from one EFetch response.

    Malformed batches are logged and skipped rather than killing a long run.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        log.error("Skipping unparseable EFetch batch: %s", exc)
        return
    # <PubmedBookArticle> entries have a different shape; we only take articles.
    for article in root.findall("./PubmedArticle"):
        record = parse_article(article)
        if record is not None:
            yield record
