"""Tests for the gold-neighbour distractor pool.

The ELink HTTP call is stubbed; what matters here is that the per-source
mapping survives, because week 4 builds the unanswerable set from it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.eutils import EutilsClient  # noqa: E402
from src.ingest.neighbors import build_links  # noqa: E402

ELINK_PAYLOAD = {
    "linksets": [
        {
            "ids": ["111"],
            "linksetdbs": [
                # ELink lists the source article as its own first neighbour.
                {"linkname": "pubmed_pubmed", "links": ["111", "222", "333", "444"]},
                {"linkname": "pubmed_pubmed_reviews", "links": ["999"]},
            ],
        },
        {
            "ids": ["555"],
            "linksetdbs": [{"linkname": "pubmed_pubmed", "links": ["555", "222"]}],
        },
        # A PMID with no neighbours at all comes back with no linksetdbs.
        {"ids": ["777"]},
    ]
}


class _StubResponse:
    def json(self):
        return ELINK_PAYLOAD


class _StubClient(EutilsClient):
    def __init__(self):
        super().__init__(cache_dir=None)
        self.calls: list[dict] = []

    def _request(self, endpoint, params):  # type: ignore[override]
        self.calls.append(params)
        return _StubResponse()


def test_neighbours_drop_self_and_other_linknames():
    client = _StubClient()
    result = client.elink_neighbors(["111", "555", "777"])
    assert result["111"] == ["222", "333", "444"], "source PMID must not be its own distractor"
    assert "999" not in result["111"], "only the requested linkname counts"
    assert result["555"] == ["222"]
    assert result["777"] == []


def test_ids_are_sent_as_repeated_fields():
    client = _StubClient()
    client.elink_neighbors(["111", "555"])
    # Comma-joined ids would make ELink merge the linksets and lose the mapping.
    assert client.calls[0]["id"] == ["111", "555"]


def test_max_per_source_truncates():
    client = _StubClient()
    assert client.elink_neighbors(["111"], max_per_source=2)["111"] == ["222", "333"]


def test_build_links_is_a_ranked_long_table():
    df = build_links(_StubClient(), ["111", "555", "777"], per_source=40)
    assert list(df.columns) == ["pubid", "neighbor_pmid", "rank"]
    first = df[df["pubid"] == "111"]
    assert first["rank"].tolist() == [1, 2, 3], "rank preserves ELink relevance order"
    assert first["neighbor_pmid"].tolist() == ["222", "333", "444"]
    # 222 is a neighbour of two different gold articles; both links are kept so
    # the unanswerable set can remove it for either question.
    assert len(df[df["neighbor_pmid"] == "222"]) == 2
    assert "777" not in set(df["pubid"]), "a source with no neighbours adds no rows"
