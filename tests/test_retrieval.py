"""Tests for collection assembly, metrics, and BM25 -- no model downloads."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.retrieval_metrics import bootstrap_ci, evaluate, gold_ranks  # noqa: E402
from src.retrieval.bm25 import BM25Retriever  # noqa: E402
from src.retrieval.corpus import Collection  # noqa: E402


def _collection(include_title: bool = False) -> Collection:
    docs = pd.DataFrame(
        {
            "doc_id": ["1", "2", "3"],
            "title": [
                "Does metformin reduce cardiovascular mortality?",
                "Semaglutide and weight loss",
                "Lace plant leaf remodelling",
            ],
            "text": [
                "BACKGROUND: We studied glucose lowering agents in a randomised cohort.",
                "METHODS: Patients received a glucagon-like peptide-1 receptor agonist.",
                "RESULTS: Programmed cell death was observed in aquatic plant tissue.",
            ],
            "source": ["gold", "distractor", "distractor"],
        }
    )
    return Collection(docs=docs, name="test", include_title=include_title)


# --- collection -------------------------------------------------------------
def test_titles_excluded_by_default():
    text = _collection().index_text
    assert text[0].startswith("BACKGROUND:")
    assert "metformin" not in text[0], "the PubMedQA title leak must stay out of the index"


def test_titles_included_when_asked():
    text = _collection(include_title=True).index_text
    assert text[0].startswith("Does metformin")
    assert "BACKGROUND:" in text[0]


def test_position_lookup_matches_doc_order():
    collection = _collection()
    assert collection.position_of() == {"1": 0, "2": 1, "3": 2}
    assert collection.doc_ids == ["1", "2", "3"]


# --- metrics ----------------------------------------------------------------
def test_gold_ranks_are_one_based_and_none_when_missing():
    assert gold_ranks([["a", "b"], ["c"]], ["b", "zz"]) == [2, None]


def test_gold_ranks_rejects_length_mismatch():
    with pytest.raises(ValueError):
        gold_ranks([["a"]], ["a", "b"])


def test_recall_is_hit_rate_with_one_gold_doc():
    retrieved = [["g", "x"], ["x", "g"], ["x", "y"]]
    m = evaluate(retrieved, ["g", "g", "g"], ks=(1, 2))
    assert m.recall_at[1] == pytest.approx(1 / 3)
    assert m.recall_at[2] == pytest.approx(2 / 3)
    assert m.not_found == 1


def test_ndcg_is_rank_sensitive_where_recall_is_not():
    top = evaluate([["g", "x", "y"]], ["g"], ks=(3,))
    bottom = evaluate([["x", "y", "g"]], ["g"], ks=(3,))
    assert top.recall_at[3] == bottom.recall_at[3] == 1.0
    assert top.ndcg_at[3] == pytest.approx(1.0)
    assert bottom.ndcg_at[3] == pytest.approx(1 / math.log2(4))
    assert top.ndcg_at[3] > bottom.ndcg_at[3]


def test_metrics_on_empty_input_do_not_divide_by_zero():
    m = evaluate([], [], ks=(10,))
    assert m.n_queries == 0 and m.recall_at[10] == 0.0 and math.isnan(m.median_rank)


def test_bootstrap_ci_brackets_the_point_estimate():
    retrieved = [["g"] if i % 4 else ["x"] for i in range(200)]
    gold = ["g"] * 200
    point = evaluate(retrieved, gold, ks=(10,)).recall_at[10]
    lo, hi = bootstrap_ci(retrieved, gold, k=10, n_boot=300)
    assert lo <= point <= hi
    assert 0.0 <= lo < hi <= 1.0


# --- BM25 -------------------------------------------------------------------
def test_bm25_ranks_the_topically_matching_document_first():
    retriever = BM25Retriever().build(_collection())
    ids, scores = retriever.search(["glucose lowering randomised cohort"], top_k=3)
    assert ids[0][0] == "1"
    assert scores[0][0] > 0


def test_bm25_search_before_build_raises():
    with pytest.raises(RuntimeError):
        BM25Retriever().search(["anything"])


def test_bm25_top_k_is_capped_at_collection_size():
    ids, _ = BM25Retriever().build(_collection()).search(["plant tissue"], top_k=50)
    assert ids.shape[1] == 3


def test_bm25_round_trips_through_disk(tmp_path):
    original = BM25Retriever().build(_collection())
    original.save(tmp_path / "idx")
    reloaded = BM25Retriever().load(tmp_path / "idx")
    query = ["glucagon-like peptide-1 receptor agonist"]
    assert list(reloaded.search(query, top_k=3)[0][0]) == list(original.search(query, top_k=3)[0][0])
