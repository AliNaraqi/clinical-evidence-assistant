"""Minimal NCBI E-utilities client: rate limiting, retries, disk cache.

NCBI allows 3 requests/second anonymously and 10/second with a free API key.
Set ``NCBI_API_KEY`` (and ``NCBI_EMAIL``, which NCBI asks for in the ``email``
parameter so they can contact you before blocking a misbehaving script).

Every EFetch batch is cached as raw XML under ``data/raw/<domain>/pubmed_xml``
so re-running a parse never re-hits the API.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import requests

log = logging.getLogger(__name__)

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "clinical-evidence-assistant"

# NCBI's documented ceilings. We stay just under them.
RATE_WITH_KEY = 9.0
RATE_WITHOUT_KEY = 2.5

# 400 is in here deliberately: the E-utilities history server intermittently
# answers a perfectly valid EFetch with "400 Bad Request" under load, and a 30k
# corpus means ~150 EFetch calls per run. A genuinely malformed request still
# fails, after max_retries, with the response body logged.
RETRY_STATUS = {400, 429, 500, 502, 503, 504}


class RateLimiter:
    """Thread-safe minimum-interval limiter."""

    def __init__(self, per_second: float) -> None:
        self._interval = 1.0 / per_second
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_at - now
            if sleep_for > 0:
                time.sleep(sleep_for)
                now = time.monotonic()
            self._next_at = now + self._interval


class EutilsClient:
    """ESearch/EFetch wrapper. Use as a context manager or call ``close()``."""

    def __init__(
        self,
        api_key: str | None = None,
        email: str | None = None,
        cache_dir: Path | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.environ.get("NCBI_API_KEY") or None
        self.email = email or os.environ.get("NCBI_EMAIL") or None
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.limiter = RateLimiter(RATE_WITH_KEY if self.api_key else RATE_WITHOUT_KEY)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = f"{TOOL_NAME} (+python-requests)"
        if not self.api_key:
            log.warning(
                "No NCBI_API_KEY set: limited to ~3 requests/second. "
                "A free key (NCBI account > Settings > API Key Management) is ~4x faster."
            )

    # --- plumbing ----------------------------------------------------------
    def _common_params(self) -> dict[str, str]:
        params = {"tool": TOOL_NAME}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        return params

    def _request(self, endpoint: str, params: dict[str, Any]) -> requests.Response:
        url = f"{EUTILS_BASE}/{endpoint}"
        merged = {**self._common_params(), **params}
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self.limiter.wait()
            try:
                resp = self.session.post(url, data=merged, timeout=self.timeout)
            except requests.RequestException as exc:  # network blip
                last_error = exc
            else:
                if resp.status_code not in RETRY_STATUS:
                    resp.raise_for_status()
                    return resp
                body = (resp.text or "").strip().replace("\n", " ")[:200]
                last_error = requests.HTTPError(
                    f"{resp.status_code} from {endpoint}: {body}", response=resp
                )
            backoff = min(2.0**attempt, 30.0)
            log.warning(
                "%s failed (attempt %d/%d): %s - retrying in %.1fs",
                endpoint, attempt + 1, self.max_retries, last_error, backoff,
            )
            time.sleep(backoff)
        raise RuntimeError(f"{endpoint} failed after {self.max_retries} attempts") from last_error

    # --- API surface --------------------------------------------------------
    def esearch_history(
        self,
        query: str,
        db: str = "pubmed",
        retmax: int = 100_000,
        mindate: int | None = None,
        maxdate: int | None = None,
        sort: str = "pub_date",
    ) -> dict[str, Any]:
        """Run ESearch on the history server.

        Returns ``{count, webenv, query_key, n_to_fetch}``. Using the history
        server means we never have to page through PMIDs client-side before
        fetching.

        Note on ordering: EFetch returns records in the result-set order, and
        ``sort="pub_date"`` is newest-first. A query matching far more records
        than ``retmax`` therefore yields only the most recent slice -- see
        ``src.ingest.pubmed`` for the year-stratified sampler that avoids this.
        """
        params: dict[str, Any] = {
            "db": db,
            "term": " ".join(query.split()),
            "usehistory": "y",
            "retmode": "json",
            "retmax": 0,
            "sort": sort,
        }
        if mindate is not None or maxdate is not None:
            params["datetype"] = "pdat"
            params["mindate"] = str(mindate or 1800)
            params["maxdate"] = str(maxdate or 3000)
        result = self._request("esearch.fcgi", params).json()["esearchresult"]
        count = int(result["count"])
        log.info("ESearch matched %d records (will fetch up to %d)", count, retmax)
        return {
            "count": count,
            "webenv": result["webenv"],
            "query_key": result["querykey"],
            "n_to_fetch": min(count, retmax),
        }

    def efetch_batches(
        self,
        webenv: str,
        query_key: str,
        n_records: int,
        db: str = "pubmed",
        batch_size: int = 200,
        start: int = 0,
        cache_key: str | None = None,
    ) -> Iterator[tuple[int, str]]:
        """Yield ``(retstart, xml)`` for each EFetch batch, caching raw XML.

        ``cache_key`` should be a stable string describing the *query* (not the
        session): WebEnv is regenerated on every ESearch, so keying the cache on
        it would miss on every run. Pass the query text; see ``cache_key_for``.
        """
        for retstart in range(start, n_records, batch_size):
            size = min(batch_size, n_records - retstart)
            cache_path = self._cache_path(db, cache_key, retstart, size)
            if cache_path is not None and cache_path.exists():
                yield retstart, cache_path.read_text(encoding="utf-8")
                continue
            xml = self._request(
                "efetch.fcgi",
                {
                    "db": db,
                    "WebEnv": webenv,
                    "query_key": query_key,
                    "retstart": retstart,
                    "retmax": size,
                    "retmode": "xml",
                },
            ).text
            if cache_path is not None:
                cache_path.write_text(xml, encoding="utf-8")
            yield retstart, xml

    def efetch_pmids(
        self, pmids: list[str], db: str = "pubmed", batch_size: int = 200
    ) -> Iterator[tuple[int, str]]:
        """Yield ``(offset, xml)`` for an explicit PMID list (gold evidence)."""
        for offset in range(0, len(pmids), batch_size):
            chunk = pmids[offset : offset + batch_size]
            key = hashlib.sha1(",".join(chunk).encode()).hexdigest()[:16]
            cache_path = (
                self.cache_dir / f"{db}_ids_{key}.xml" if self.cache_dir else None
            )
            if cache_path is not None and cache_path.exists():
                yield offset, cache_path.read_text(encoding="utf-8")
                continue
            xml = self._request(
                "efetch.fcgi", {"db": db, "id": ",".join(chunk), "retmode": "xml"}
            ).text
            if cache_path is not None:
                cache_path.write_text(xml, encoding="utf-8")
            yield offset, xml

    def elink_neighbors(
        self,
        pmids: list[str],
        linkname: str = "pubmed_pubmed",
        batch_size: int = 50,
        max_per_source: int = 60,
    ) -> dict[str, list[str]]:
        """Related-article neighbours for each PMID, best match first.

        ELink returns one linkset per ``id`` parameter (comma-joined ids get
        merged instead, which would lose the per-source mapping we need), so
        the ids go in as repeated form fields. The source PMID is always its own
        first neighbour and is dropped.
        """
        neighbours: dict[str, list[str]] = {}
        for offset in range(0, len(pmids), batch_size):
            chunk = pmids[offset : offset + batch_size]
            cache_path = (
                self.cache_dir / f"elink_{linkname}_{cache_key_for(*chunk)}.json"
                if self.cache_dir
                else None
            )
            if cache_path is not None and cache_path.exists():
                payload = json.loads(cache_path.read_text())
            else:
                payload = self._request(
                    "elink.fcgi",
                    {
                        "dbfrom": "pubmed",
                        "db": "pubmed",
                        "linkname": linkname,
                        "id": chunk,
                        "retmode": "json",
                    },
                ).json()
                if cache_path is not None:
                    cache_path.write_text(json.dumps(payload))

            for linkset in payload.get("linksets", []):
                ids = linkset.get("ids") or []
                if not ids:
                    continue
                source = str(ids[0])
                links: list[str] = []
                for linksetdb in linkset.get("linksetdbs", []):
                    if linksetdb.get("linkname") != linkname:
                        continue
                    links = [str(x) for x in linksetdb.get("links", []) if str(x) != source]
                neighbours[source] = links[:max_per_source]
            log.info(
                "ELink %s: %d/%d source PMIDs resolved",
                linkname, min(offset + batch_size, len(pmids)), len(pmids),
            )
        return neighbours

    def _cache_path(
        self, db: str, cache_key: str | None, retstart: int, size: int
    ) -> Path | None:
        if self.cache_dir is None or cache_key is None:
            return None
        return self.cache_dir / f"{db}_{cache_key}_{retstart:07d}_{size}.xml"

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "EutilsClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def cache_key_for(*parts: object) -> str:
    """Stable short hash for cache filenames (query text, date window, ...)."""
    joined = "|".join(" ".join(str(p).split()) for p in parts)
    return hashlib.sha1(joined.encode()).hexdigest()[:12]
