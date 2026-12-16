"""Ingest Health Canada product monographs for a domain.

    python -m src.ingest.health_canada --config configs/t2dm.yaml
    python -m src.ingest.health_canada --config configs/t2dm.yaml --max-monographs 5

Three steps:

1. **Select products.** The Drug Product Database API serves its whole tables in
   one request each (``drugproduct`` 58k rows, ``status``, ``activeingredient``
   121k rows), so we pull those once and join locally instead of issuing a
   request per drug code -- metformin alone has 252 products.
2. **Resolve monographs.** The PDF link is not in the API; it lives on the DPD
   product page as a ``pdf.hres.ca/dpd_pm/*.PDF`` URL, so we scrape that one
   link per selected product and dedupe (generics of the same brand often share
   a monograph).
3. **Extract sections.** Monographs follow Health Canada's numbered template
   (1 INDICATIONS, 2 CONTRAINDICATIONS, 4 DOSAGE AND ADMINISTRATION,
   7 WARNINGS AND PRECAUTIONS, ...), which is exactly the chunk boundary the
   plan asks for: a cited claim should point at a named section, not page 43.

Output: ``data/processed/<domain>/monograph_sections.parquet``, one row per
(monograph, top-level section).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests

from src.config import Config, load_config
from src.ingest.eutils import RateLimiter

log = logging.getLogger(__name__)

API_BASE = "https://health-products.canada.ca/api/drug"
INFO_URL = "https://health-products.canada.ca/dpd-bdpp/info"
USER_AGENT = "clinical-evidence-assistant (research project; contact via repo)"
OUTPUT_NAME = "monograph_sections.parquet"

# Health Canada hosts monograph PDFs here; the link only appears on the DPD page.
_PDF_LINK = re.compile(r'https://pdf\.hres\.ca/dpd_pm/[0-9A-Za-z_]+\.PDF', re.I)

# Numbered heading in the extracted text. Three spellings are in live use:
#   "1 INDICATIONS"        "2. Contraindications"       "4.2 Recommended Dose"
# so the number may carry a trailing dot and the title may be title-case.
# PDF extraction often puts a newline between the number and the title, hence
# the per-line normalisation in `_normalise` before matching.
# Title-case titles make this pattern loose enough to match the odd line of
# prose; `_ordered_run` is what keeps the result honest.
_WS = re.compile(r"[ \t]+")

_HEADING_UPPER = re.compile(
    r"^(?P<num>\d{1,2})\.?(?:(?P<sub>\d{1,2})\.?)?\s+"
    r"(?P<title>[A-Z][A-Z0-9 ,/&()\-']{3,70})$",
    re.M,
)
_HEADING_TITLE = re.compile(
    r"^(?P<num>\d{1,2})\.?(?:(?P<sub>\d{1,2})\.?)?\s+"
    r"(?P<title>[A-Z][A-Za-z0-9 ,/&()\-']{3,70})$",
    re.M,
)

# Health Canada rewrote the monograph template around 2016. New monographs use
# numbered sections ("1 INDICATIONS"); pre-2016 ones -- still the current PDF
# for many generics -- use bare uppercase headings ("INDICATIONS AND CLINICAL
# USE"). Both are in the live database, so both have to parse.
LEGACY_HEADINGS = (
    "SUMMARY PRODUCT INFORMATION",
    "INDICATIONS AND CLINICAL USE",
    "INDICATIONS",
    "CONTRAINDICATIONS",
    "WARNINGS AND PRECAUTIONS",
    "PRECAUTIONS",
    "WARNINGS",
    "SYMPTOMS AND TREATMENT OF OVERDOSAGE",
    "AVAILABILITY OF DOSAGE FORMS",
    "PHARMACOLOGY",
    "ADVERSE REACTIONS",
    "DRUG INTERACTIONS",
    "DOSAGE AND ADMINISTRATION",
    "OVERDOSAGE",
    "ACTION AND CLINICAL PHARMACOLOGY",
    "STORAGE AND STABILITY",
    "SPECIAL HANDLING INSTRUCTIONS",
    "DOSAGE FORMS, COMPOSITION AND PACKAGING",
    "PHARMACEUTICAL INFORMATION",
    "CLINICAL TRIALS",
    "DETAILED PHARMACOLOGY",
    "MICROBIOLOGY",
    "TOXICOLOGY",
    "NON-CLINICAL TOXICOLOGY",
    "REFERENCES",
)
# Longest-first so a shorter heading cannot claim the prefix of a longer one
# ("INDICATIONS" vs "INDICATIONS AND CLINICAL USE").
_LEGACY_HEADING = re.compile(
    r"^(?P<title>"
    + "|".join(re.escape(h) for h in sorted(LEGACY_HEADINGS, key=len, reverse=True))
    + r")\.?$",
    re.M,
)

# Both templates map onto one key so a citation ("contraindications of X") and a
# section filter behave the same regardless of which template the PDF uses.
# Order matters: "CONTRAINDICATIONS" contains "INDICATIONS", so the more
# specific rule has to be tested first.
_CANONICAL_RULES: tuple[tuple[str, str], ...] = (
    ("contraindications", "CONTRAINDICATION"),
    ("indications", "INDICATION"),
    ("warnings", "WARNING"),
    ("warnings", "PRECAUTION"),
    ("dosage", "DOSAGE AND ADMINISTRATION"),
    ("dosage_forms", "DOSAGE FORMS"),
    ("overdosage", "OVERDOSAGE"),
    ("adverse_reactions", "ADVERSE REACTIONS"),
    ("interactions", "DRUG INTERACTIONS"),
    ("pharmacology", "PHARMACOLOGY"),
    ("pharmaceutical_info", "PHARMACEUTICAL INFORMATION"),
    ("clinical_trials", "CLINICAL TRIALS"),
    ("microbiology", "MICROBIOLOGY"),
    ("toxicology", "TOXICOLOGY"),
    ("storage", "STORAGE"),
    ("patient_info", "PATIENT MEDICATION INFORMATION"),
)


def canonical_section(title: str) -> str:
    """Map a heading from either template onto a stable key."""
    upper = title.upper()
    for key, needle in _CANONICAL_RULES:
        if needle in upper:
            return key
    return "other"


@dataclass(frozen=True)
class Section:
    number: int | None
    subsection: str | None
    title: str
    text: str

    @property
    def canonical(self) -> str:
        return canonical_section(self.title)


class DPDClient:
    """Drug Product Database client: bulk tables + monograph link scraping."""

    def __init__(self, cache_dir: Path, per_second: float = 2.0, timeout: float = 180.0) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.limiter = RateLimiter(per_second)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def _get(self, url: str, **kwargs: Any) -> requests.Response:
        self.limiter.wait()
        resp = self.session.get(url, timeout=self.timeout, **kwargs)
        resp.raise_for_status()
        return resp

    def table(self, name: str, refresh: bool = False) -> pd.DataFrame:
        """Fetch a whole DPD table (cached as JSON on disk)."""
        path = self.cache_dir / f"{name}.json"
        if path.exists() and not refresh:
            rows = json.loads(path.read_text())
        else:
            log.info("downloading DPD table %r", name)
            rows = self._get(f"{API_BASE}/{name}/", params={"lang": "en", "type": "json"}).json()
            path.write_text(json.dumps(rows))
        log.info("DPD table %r: %d rows", name, len(rows))
        return pd.DataFrame(rows)

    def monograph_url(self, drug_code: int) -> str | None:
        """Scrape the monograph PDF URL off a product's DPD page."""
        cache_path = self.cache_dir / "monograph_urls.json"
        cache: dict[str, str | None] = (
            json.loads(cache_path.read_text()) if cache_path.exists() else {}
        )
        key = str(drug_code)
        if key in cache:
            return cache[key]
        html = self._get(INFO_URL, params={"code": drug_code, "lang": "eng"}).text
        match = _PDF_LINK.search(html)
        cache[key] = match.group(0) if match else None
        cache_path.write_text(json.dumps(cache))
        return cache[key]

    def download_pdf(self, url: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / url.rsplit("/", 1)[-1]
        if not dest.exists():
            dest.write_bytes(self._get(url).content)
            log.info("downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return dest

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "DPDClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --- product selection ------------------------------------------------------
def select_products(
    client: DPDClient, ingredients: Iterable[str], statuses: Iterable[str]
) -> pd.DataFrame:
    """Marketed products containing the target ingredients, one per brand.

    Deduplicated to one representative drug code per (brand, company): the
    monograph is a property of the brand, not of each pack size or strength.
    """
    wanted = {i.strip().upper() for i in ingredients}
    keep_status = {s.strip().upper() for s in statuses}

    ai = client.table("activeingredient")
    products = client.table("drugproduct")
    status = client.table("status")

    ai = ai[ai["ingredient_name"].str.upper().isin(wanted)]
    log.info("%d product-ingredient rows match %d target ingredients", len(ai), len(wanted))

    # One row per drug code, with every matched ingredient collapsed into a list
    # so combination products (e.g. Synjardy) keep both names.
    per_code = (
        ai.groupby("drug_code")["ingredient_name"]
        .apply(lambda s: sorted({v.upper() for v in s}))
        .rename("ingredients")
        .reset_index()
    )

    status = status[status["status"].str.upper().isin(keep_status)]
    df = per_code.merge(
        products[["drug_code", "drug_identification_number", "brand_name", "company_name", "class_name"]],
        on="drug_code",
        how="inner",
    ).merge(
        status[["drug_code", "status", "original_market_date"]], on="drug_code", how="inner"
    )
    df = df[df["class_name"].str.upper() == "HUMAN"]
    log.info("%d marketed human products for target ingredients", len(df))

    df["brand_key"] = df["brand_name"].str.upper().str.strip()
    df = (
        df.sort_values(["brand_key", "company_name", "drug_code"])
        .drop_duplicates(subset=["brand_key", "company_name"], keep="first")
        .reset_index(drop=True)
    )
    log.info("deduplicated to %d distinct brand/company monographs", len(df))
    return df


# --- PDF section extraction -------------------------------------------------
def _normalise(text: str) -> str:
    """Collapse intra-line whitespace and the newline PDF puts after a number."""
    lines = [_WS.sub(" ", line).strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    # "1" / "INDICATIONS" split across two lines -> "1 INDICATIONS"
    return re.sub(r"^(\d{1,2}(?:\.\d{1,2})?\.?)\n(?=[A-Z])", r"\1 ", joined, flags=re.M)


# "Page 22 of 46" -- often embedded in a longer footer line, which is why it is
# stripped as a substring before repeated-line detection runs: with the varying
# number removed, "TRAJENTA Product Monograph Page 22 of 46" collapses to a
# constant line that detection can then recognise as furniture.
_PAGE_MARKER = re.compile(r"\bpage\s+\d{1,4}\s+of\s+\d{1,4}\b", re.I)
# A line that is nothing but a number is a bare page number.
_BARE_NUMBER = re.compile(r"^\d{1,4}$")


def _strip_running_text(pages: list[str], min_page_fraction: float = 0.25) -> str:
    """Drop page furniture before sections are cut.

    Every page of a monograph repeats a header/footer (the brand name, a
    document control number, "Page 22 of 46"). Left in, that text lands inside
    whatever section spans the page break, so it ends up in the embedded chunk
    and in the text the citation verifier checks a claim against. Any short line
    repeated across a quarter of the pages is furniture, not content.
    """
    if not pages:
        return ""
    cleaned = [
        [_PAGE_MARKER.sub("", line).strip() for line in page.splitlines()] for page in pages
    ]

    counts: dict[str, int] = {}
    for page in cleaned:
        for line in {ln for ln in page if ln}:
            if len(line) <= 120:
                counts[line] = counts.get(line, 0) + 1
    threshold = max(2, int(len(cleaned) * min_page_fraction))
    furniture = {line for line, n in counts.items() if n >= threshold}

    kept: list[str] = []
    for page in cleaned:
        for line in page:
            if not line or line in furniture or _BARE_NUMBER.match(line):
                continue
            kept.append(line)
    return "\n".join(kept)


def extract_text(pdf_path: Path) -> str:
    import fitz  # PyMuPDF; imported lazily so retrieval code need not depend on it

    with fitz.open(pdf_path) as doc:
        pages = [_normalise(page.get_text()) for page in doc]
    return _strip_running_text(pages)


def _parse_legacy_sections(text: str, min_body_chars: int) -> list[Section]:
    """Split a pre-2016 monograph on its bare uppercase headings."""
    matches = list(_LEGACY_HEADING.finditer(text))
    if not matches:
        return []
    sections: list[Section] = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if len(body) >= min_body_chars:
            sections.append(Section(None, None, match.group("title").rstrip("."), body))
    # The table of contents repeats every heading, so a title can appear twice;
    # keep the longest body for each, which is always the real section.
    best: dict[str, Section] = {}
    for section in sections:
        if section.title not in best or len(section.text) > len(best[section.title].text):
            best[section.title] = section
    return [s for s in sections if best[s.title] is s]


def _ordered_run(matches: list[re.Match[str]], start_idx: int) -> list[re.Match[str]]:
    """Headings from ``start_idx`` whose top-level numbers never go backwards.

    Monograph sections are numbered in order, so anything that would move the
    number backwards is a table-of-contents echo or a cross-reference in prose
    ("see 10 CLINICAL PHARMACOLOGY"), not a heading.
    """
    run: list[re.Match[str]] = []
    last = 0
    for match in matches[start_idx:]:
        num = int(match.group("num"))
        if match.group("sub"):
            # A subsection only counts inside the section it belongs to.
            if num == last:
                run.append(match)
            continue
        # Strictly increasing: a repeated top-level number means we have run
        # from one listing of the sections into another (the "Recent Major
        # Label Changes" table and the TOC both enumerate them before the body).
        if num <= last:
            continue
        run.append(match)
        last = num
    return run


def _parse_numbered_sections(
    text: str, pattern: re.Pattern[str], min_body_chars: int
) -> list[Section]:
    """Split a numbered-template monograph using one heading spelling.

    Every heading also appears in the table of contents, and the TOC block is
    long enough to look like real body text, so instead of guessing where the
    body starts we try every candidate section-1 heading and keep the one
    yielding the longest in-order run -- ties going to the later start, since
    the body always follows the listings.
    """
    matches = list(pattern.finditer(text))
    if not matches:
        return []

    candidates = [
        i for i, m in enumerate(matches) if m.group("num") == "1" and not m.group("sub")
    ] or [0]
    best_run = max(
        (_ordered_run(matches, i) for i in candidates),
        key=lambda run: (len(run), run[0].start() if run else 0),
    )

    spans: list[Section] = []
    for i, match in enumerate(best_run):
        end = best_run[i + 1].start() if i + 1 < len(best_run) else len(text)
        spans.append(
            Section(
                number=int(match.group("num")),
                subsection=match.group("sub"),
                title=match.group("title").strip(),
                text=text[match.end() : end].strip(),
            )
        )

    # Merge subsections into their parent so a citation names a real section.
    merged: list[Section] = []
    for span in spans:
        if merged and merged[-1].number == span.number:
            parent = merged[-1]
            body = (
                f"{parent.text}\n\n{span.title}\n{span.text}".strip()
                if span.subsection
                else f"{parent.text}\n\n{span.text}".strip()
            )
            merged[-1] = Section(parent.number, None, parent.title, body)
        else:
            merged.append(Section(span.number, None, span.title, span.text))

    return [s for s in merged if len(s.text) >= min_body_chars]


def _quality(sections: list[Section]) -> tuple[int, int]:
    """Rank a candidate parse: named sections first, then total text.

    A monograph that yields many recognised sections (indications, dosage,
    warnings, ...) was parsed with the right heading spelling; one that yields
    two sections of "other" was not.
    """
    named = {s.canonical for s in sections} - {"other"}
    return len(named), sum(len(s.text) for s in sections)


def parse_sections(text: str, min_body_chars: int = 40) -> list[Section]:
    """Split monograph text into top-level sections.

    Health Canada monographs in the live database use three heading spellings:
    numbered upper-case ("1 INDICATIONS"), numbered title-case
    ("2. Contraindications"), and the pre-2016 template's bare upper-case
    headings ("INDICATIONS AND CLINICAL USE"). One regex permissive enough for
    all three also matches prose, so we run each strategy and keep whichever
    parse looks most like a monograph.

    ``min_body_chars`` is deliberately low. A real CONTRAINDICATIONS section can
    be a single sentence, and it is the last section this corpus can afford to
    drop; table-of-contents stubs are excluded structurally (by the in-order run
    and the longest-body rule), not by length.
    """
    candidates = [
        _parse_numbered_sections(text, _HEADING_UPPER, min_body_chars),
        _parse_numbered_sections(text, _HEADING_TITLE, min_body_chars),
        _parse_legacy_sections(text, min_body_chars),
    ]
    return max(candidates, key=_quality)


def build_rows(product: pd.Series, sections: list[Section], url: str) -> list[dict[str, Any]]:
    doc_id = url.rsplit("/", 1)[-1].replace(".PDF", "").replace(".pdf", "")
    return [
        {
            "doc_id": f"HCPM:{doc_id}",
            "drug_code": int(product["drug_code"]),
            "din": str(product["drug_identification_number"]),
            "brand_name": product["brand_name"],
            "company_name": product["company_name"],
            "ingredients": list(product["ingredients"]),
            "section_number": section.number,
            "section_title": section.title,
            "canonical_section": section.canonical,
            "text": section.text,
            "source_url": url,
            "source": "health_canada_monograph",
        }
        for section in sections
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--max-monographs", type=int, default=None, help="cap monographs (smoke test)")
    parser.add_argument("--refresh-tables", action="store_true", help="re-download DPD bulk tables")
    parser.add_argument("--out", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    section = cfg.section("health_canada")
    pdf_dir = cfg.raw_dir / "monographs"

    rows: list[dict[str, Any]] = []
    with DPDClient(cache_dir=cfg.raw_dir / "dpd") as client:
        if args.refresh_tables:
            for name in ("activeingredient", "drugproduct", "status"):
                client.table(name, refresh=True)
        products = select_products(
            client,
            ingredients=section.get("ingredients", []),
            statuses=section.get("statuses", ["MARKETED"]),
        )
        if args.max_monographs:
            products = products.head(args.max_monographs)

        seen_urls: set[str] = set()
        for _, product in products.iterrows():
            try:
                url = client.monograph_url(int(product["drug_code"]))
            except requests.RequestException as exc:
                log.warning("DPD page for %s failed: %s", product["brand_name"], exc)
                continue
            if not url:
                log.debug("no monograph PDF for %s (%s)", product["brand_name"], product["drug_code"])
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            try:
                pdf_path = client.download_pdf(url, pdf_dir)
                sections = parse_sections(extract_text(pdf_path))
            except Exception as exc:  # a single bad PDF must not kill the run
                log.warning("monograph %s failed: %s: %s", url, type(exc).__name__, exc)
                continue
            if not sections:
                log.warning("no sections parsed from %s (%s)", url, product["brand_name"])
                continue
            rows.extend(build_rows(product, sections, url))
            log.info("%s: %d sections", product["brand_name"], len(sections))

    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else cfg.processed_dir / OUTPUT_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, compression="zstd")
    log.info(
        "wrote %s (%d sections from %d monographs)",
        out, len(df), df["doc_id"].nunique() if not df.empty else 0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
