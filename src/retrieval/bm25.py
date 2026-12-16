"""Sparse retrieval with BM25 (``bm25s``), CPU only.

Lexical retrieval is the baseline every dense model has to beat, and on
biomedical text it is a genuinely strong one: drug names, gene symbols and
dosages are exact tokens that embeddings tend to blur.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.retrieval.corpus import Collection

log = logging.getLogger(__name__)

# English stopwords plus the words that structured abstracts put in front of
# every section; they carry no discriminative signal here.
EXTRA_STOPWORDS = ("background", "methods", "results", "conclusion", "conclusions", "objective")


class BM25Retriever:
    """Okapi BM25 over the collection's index text."""

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, stemmer: bool = True) -> None:
        self.k1 = k1
        self.b = b
        self.use_stemmer = stemmer
        self._index = None
        self._doc_ids: list[str] = []
        self._stemmer = None

    def _tokenize(self, texts: list[str], is_query: bool = False):
        import bm25s

        # Queries come back as token *strings* (return_ids=False): the index
        # vocabulary is fixed at build time, and letting bm25s map query tokens
        # itself is what keeps out-of-vocabulary query terms from shifting ids.
        return bm25s.tokenize(
            texts,
            stopwords="en",
            stemmer=self._stemmer,
            show_progress=False,
            return_ids=not is_query,
        )

    def build(self, collection: Collection) -> "BM25Retriever":
        import bm25s

        if self.use_stemmer:
            import Stemmer

            self._stemmer = Stemmer.Stemmer("english")

        self._doc_ids = collection.doc_ids
        log.info("tokenising %d documents for BM25", len(self._doc_ids))
        tokens = self._tokenize(collection.index_text)
        self._index = bm25s.BM25(k1=self.k1, b=self.b)
        self._index.index(tokens, show_progress=False)
        log.info("BM25 index built over %d documents", len(self._doc_ids))
        return self

    def search(self, queries: list[str], top_k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(doc_ids, scores)``, both shaped (n_queries, top_k)."""
        if self._index is None:
            raise RuntimeError("call build() first")
        tokens = self._tokenize(queries, is_query=True)
        indices, scores = self._index.retrieve(
            tokens, k=min(top_k, len(self._doc_ids)), show_progress=False
        )
        ids = np.asarray(self._doc_ids, dtype=object)[indices]
        return ids, scores

    def save(self, path: Path) -> None:
        if self._index is None:
            raise RuntimeError("call build() first")
        path.mkdir(parents=True, exist_ok=True)
        self._index.save(str(path), allow_pickle=True)
        np.save(path / "doc_ids.npy", np.asarray(self._doc_ids, dtype=object), allow_pickle=True)

    def load(self, path: Path) -> "BM25Retriever":
        import bm25s

        if self.use_stemmer:
            import Stemmer

            self._stemmer = Stemmer.Stemmer("english")
        self._index = bm25s.BM25.load(str(path), allow_pickle=True)
        self._doc_ids = np.load(path / "doc_ids.npy", allow_pickle=True).tolist()
        log.info("loaded BM25 index (%d documents) from %s", len(self._doc_ids), path)
        return self
