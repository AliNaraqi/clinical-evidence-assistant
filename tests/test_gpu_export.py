"""Tests for the GPU export bridge.

The export deliberately omits the concatenated ``index_text`` to halve the
upload, so ``notebooks/encode_gpu.py`` rebuilds it. That makes the two files a
coupled pair: if ``Collection.index_text`` changes and the notebook does not,
BGE would silently encode different text than BM25 indexed and the ablation
would compare two different corpora. These tests pin the contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.corpus import Collection  # noqa: E402
from src.retrieval.gpu_export import fingerprint  # noqa: E402


def _collection(include_title: bool) -> Collection:
    docs = pd.DataFrame(
        {
            "doc_id": ["1", "2"],
            "title": ["Does metformin help?", "  Padded title  "],
            "text": ["BACKGROUND: A cohort study.", "  RESULTS: Leading space.  "],
            "source": ["gold", "distractor"],
        }
    )
    return Collection(docs=docs, include_title=include_title)


def _notebook_reconstruction(docs: pd.DataFrame, include_title: bool) -> list[str]:
    """Copy of the logic in notebooks/encode_gpu.py -- keep the two in step."""
    titles = docs["title"].fillna("").tolist()
    bodies = docs["text"].fillna("").tolist()
    if include_title:
        return [f"{t.strip()}\n{b.strip()}".strip() for t, b in zip(titles, bodies)]
    return [b.strip() for b in bodies]


@pytest.mark.parametrize("include_title", [False, True])
def test_notebook_rebuilds_index_text_exactly(include_title: bool):
    collection = _collection(include_title)
    rebuilt = _notebook_reconstruction(collection.docs, include_title)
    assert rebuilt == collection.index_text


def test_notebook_file_still_contains_the_reconstruction():
    # Cheap guard: if someone deletes the rebuild from the notebook, the test
    # above would keep passing against a copy that no longer ships.
    source = (Path(__file__).resolve().parents[1] / "notebooks" / "encode_gpu.py").read_text()
    assert "index_text = " in source
    assert 'manifest["include_title"]' in source


# --- fingerprint ------------------------------------------------------------
def test_fingerprint_is_stable_for_identical_input():
    assert fingerprint(["1", "2"], ["a", "bb"]) == fingerprint(["1", "2"], ["a", "bb"])


def test_fingerprint_detects_reordering():
    assert fingerprint(["1", "2"], ["a", "bb"]) != fingerprint(["2", "1"], ["bb", "a"])


def test_fingerprint_detects_added_or_changed_documents():
    base = fingerprint(["1", "2"], ["a", "bb"])
    assert base != fingerprint(["1", "2", "3"], ["a", "bb", "c"]), "row count must matter"
    assert base != fingerprint(["1", "9"], ["a", "bb"]), "doc ids must matter"
    assert base != fingerprint(["1", "2"], ["a", "bbb"]), "text length must matter"
