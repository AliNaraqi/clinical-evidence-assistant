"""Dense retrieval with FAISS, CPU only.

Two encoder families, because they are not interchangeable:

``MedCPT`` (``ncbi/MedCPT-Query-Encoder`` + ``ncbi/MedCPT-Article-Encoder``)
    **Asymmetric**: queries and articles go through different encoders, trained
    together on 255M PubMed search-log click pairs. The article encoder takes
    title and abstract as a sentence *pair*, not one concatenated string, so it
    cannot be driven through the symmetric sentence-transformers path. Both use
    CLS pooling, no normalisation in the original recipe -- we L2-normalise so
    FAISS inner product gives cosine similarity.

``BGE`` (``BAAI/bge-small-en-v1.5``)
    **Symmetric** general-domain baseline via sentence-transformers, with the
    query instruction prefix the model was trained with. Much smaller and
    faster; the point of the comparison is whether in-domain training beats a
    good general model on clinical questions.

Both write a FAISS ``IndexFlatIP`` -- exact search. At ~40k documents an
approximate index would save nothing worth the recall it costs.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from src.retrieval.corpus import Collection

log = logging.getLogger(__name__)

MEDCPT_QUERY = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE = "ncbi/MedCPT-Article-Encoder"
BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class Encoder:
    """Common interface so the eval harness does not care which model it has."""

    name = "encoder"
    dim = 0

    def encode_documents(self, collection: Collection, batch_size: int) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(self, queries: list[str], batch_size: int) -> np.ndarray:
        raise NotImplementedError


class MedCPTEncoder(Encoder):
    name = "medcpt"

    def __init__(self, max_length: int = 512, threads: int | None = None) -> None:
        import torch

        torch.set_num_threads(threads or os.cpu_count() or 4)
        self.max_length = max_length
        self._torch = torch
        self._q_tok = self._q_model = None
        self._a_tok = self._a_model = None
        self.dim = 768

    def _load(self, which: str):
        from transformers import AutoModel, AutoTokenizer

        repo = MEDCPT_QUERY if which == "query" else MEDCPT_ARTICLE
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModel.from_pretrained(repo).eval()
        log.info("loaded %s", repo)
        return tok, model

    def _embed(self, tok, model, first: list[str], second: list[str] | None, batch_size: int):
        out = []
        total = len(first)
        for start in range(0, total, batch_size):
            a = first[start : start + batch_size]
            b = second[start : start + batch_size] if second is not None else None
            encoded = (
                tok(a, b, truncation=True, padding=True, max_length=self.max_length, return_tensors="pt")
                if b is not None
                else tok(a, truncation=True, padding=True, max_length=self.max_length, return_tensors="pt")
            )
            with self._torch.no_grad():
                # CLS pooling, as in the MedCPT model card.
                vectors = model(**encoded).last_hidden_state[:, 0, :]
            out.append(vectors.numpy().astype("float32"))
            if (start // batch_size) % 25 == 0:
                log.info("  encoded %d/%d", min(start + batch_size, total), total)
        return _l2_normalise(np.vstack(out))

    def encode_documents(self, collection: Collection, batch_size: int = 16) -> np.ndarray:
        if self._a_model is None:
            self._a_tok, self._a_model = self._load("article")
        bodies = collection.docs["text"].fillna("").tolist()
        if not collection.include_title:
            # Titles are excluded from the eval index (PubMedQA title leak).
            # Pass the abstract as a *single* segment rather than pairing it
            # with an empty title: "[CLS] [SEP] abstract [SEP]" is a shape the
            # article encoder never saw in training.
            return self._embed(self._a_tok, self._a_model, bodies, None, batch_size)
        titles = collection.docs["title"].fillna("").tolist()
        return self._embed(self._a_tok, self._a_model, titles, bodies, batch_size)

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        if self._q_model is None:
            self._q_tok, self._q_model = self._load("query")
        return self._embed(self._q_tok, self._q_model, queries, None, batch_size)


class BGEEncoder(Encoder):
    name = "bge-small"

    def __init__(self, model_name: str = BGE_SMALL, max_length: int = 512) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.model.max_seq_length = max_length
        self.dim = self.model.get_sentence_embedding_dimension()
        log.info("loaded %s (dim=%d)", model_name, self.dim)

    def encode_documents(
        self, collection: Collection, batch_size: int = 32, log_every: int = 5000
    ) -> np.ndarray:
        # Encoded in chunks purely so a 30-minute CPU run reports progress;
        # sentence-transformers' own progress bar is useless in a log file.
        texts = collection.index_text
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), log_every):
            chunk = texts[start : start + log_every]
            chunks.append(
                self.model.encode(
                    chunk,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            )
            log.info("  encoded %d/%d", min(start + log_every, len(texts)), len(texts))
        return np.vstack(chunks).astype("float32")

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        vectors = self.model.encode(
            [BGE_QUERY_PREFIX + q for q in queries],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.astype("float32")


def build_encoder(name: str, **kwargs) -> Encoder:
    if name == "medcpt":
        return MedCPTEncoder(**kwargs)
    if name in ("bge", "bge-small"):
        return BGEEncoder(**kwargs)
    raise ValueError(f"unknown encoder {name!r} (use 'medcpt' or 'bge-small')")


class DenseRetriever:
    """FAISS exact inner-product search over L2-normalised embeddings."""

    def __init__(self, encoder: Encoder) -> None:
        self.encoder = encoder
        self.name = f"dense-{encoder.name}"
        self._index = None
        self._doc_ids: list[str] = []

    def build(self, collection: Collection, batch_size: int = 16) -> "DenseRetriever":
        import faiss

        log.info("encoding %d documents with %s", len(collection), self.encoder.name)
        vectors = self.encoder.encode_documents(collection, batch_size=batch_size)
        self._doc_ids = collection.doc_ids
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        log.info("FAISS index: %d vectors, dim %d", self._index.ntotal, vectors.shape[1])
        return self

    def search(self, queries: list[str], top_k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        if self._index is None:
            raise RuntimeError("call build() or load() first")
        query_vectors = self.encoder.encode_queries(queries)
        scores, indices = self._index.search(query_vectors, min(top_k, len(self._doc_ids)))
        ids = np.asarray(self._doc_ids, dtype=object)[indices]
        return ids, scores

    def save(self, path: Path) -> None:
        import faiss

        if self._index is None:
            raise RuntimeError("call build() first")
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        np.save(path / "doc_ids.npy", np.asarray(self._doc_ids, dtype=object), allow_pickle=True)
        log.info("saved FAISS index to %s", path)

    def load(self, path: Path) -> "DenseRetriever":
        import faiss

        self._index = faiss.read_index(str(path / "index.faiss"))
        self._doc_ids = np.load(path / "doc_ids.npy", allow_pickle=True).tolist()
        log.info("loaded FAISS index (%d vectors) from %s", self._index.ntotal, path)
        return self
