"""Encode the exported collection on a free GPU (Kaggle / Colab).

This file is meant to be *copied into a GPU notebook*, not run locally. It has
no dependency on the project package, so a single paste is enough.

Steps
-----
1. Locally:  ``python -m src.retrieval.gpu_export export``
   -> writes ``data/interim/<domain>/gpu_export/``
2. Upload that folder to Kaggle (Add Data > New Dataset) or Colab (Drive).
3. Set ``EXPORT_DIR`` / ``OUT_DIR`` below, turn the accelerator on (T4 is fine),
   and run. Expect ~2-4 minutes for both encoders on ~40k abstracts.
4. Download ``OUT_DIR`` and locally run
   ``python -m src.retrieval.gpu_export import --dir <downloaded folder>``

The import step validates row counts and the collection fingerprint, so a
mismatched or stale upload fails loudly instead of silently corrupting metrics.
"""

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

# --- paths: edit these two -------------------------------------------------
EXPORT_DIR = "/kaggle/input/clinical-evidence-gpu-export"   # holds documents.parquet
OUT_DIR = "/kaggle/working/gpu_out"

BATCH_SIZE = 128          # a T4 handles 128 at 512 tokens; drop to 64 if OOM
MAX_LENGTH = 512
QUERY_MAX_LENGTH = 64     # MedCPT's query encoder is trained on short queries

MEDCPT_QUERY = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE = "ncbi/MedCPT-Article-Encoder"
BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def l2_normalise(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def encode_cls(repo, first, second=None, batch_size=BATCH_SIZE, max_length=MAX_LENGTH):
    """CLS-pooled embeddings, as both MedCPT encoders expect."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(device).eval()
    if device == "cuda":
        model = model.half()

    out = []
    total = len(first)
    for start in range(0, total, batch_size):
        a = first[start : start + batch_size]
        b = second[start : start + batch_size] if second is not None else None
        encoded = tokenizer(
            a, b, truncation=True, padding=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            vectors = model(**encoded).last_hidden_state[:, 0, :]
        out.append(vectors.float().cpu().numpy())
        if start % (batch_size * 40) == 0:
            print(f"  {repo.split('/')[-1]}: {min(start + batch_size, total)}/{total}", flush=True)

    del model
    torch.cuda.empty_cache()
    return l2_normalise(np.vstack(out)).astype("float32")


def main():
    import json
    import os

    os.makedirs(OUT_DIR, exist_ok=True)
    docs = pd.read_parquet(f"{EXPORT_DIR}/documents.parquet")
    queries = pd.read_parquet(f"{EXPORT_DIR}/queries.parquet")
    manifest = json.load(open(f"{EXPORT_DIR}/manifest.json"))
    print(f"{len(docs)} documents, {len(queries)} queries, "
          f"include_title={manifest['include_title']}, fp={manifest['fingerprint']}")
    assert len(docs) == manifest["n_documents"], "documents.parquet does not match the manifest"

    titles = docs["title"].fillna("").tolist()
    bodies = docs["text"].fillna("").tolist()
    question_list = queries["question"].tolist()

    # Rebuilt here rather than shipped, to keep the upload small. Must match
    # Collection.index_text in src/retrieval/corpus.py.
    # Each field is stripped before joining, matching Collection.index_text.
    if manifest["include_title"]:
        index_text = [f"{t.strip()}\n{b.strip()}".strip() for t, b in zip(titles, bodies)]
    else:
        index_text = [b.strip() for b in bodies]

    # --- MedCPT: asymmetric, (title, abstract) sentence pair ---------------
    # When titles are excluded (the PubMedQA title leak), the abstract goes in
    # as a single segment -- an empty title is a shape the encoder never saw.
    if manifest["include_title"]:
        doc_vectors = encode_cls(MEDCPT_ARTICLE, titles, bodies)
    else:
        doc_vectors = encode_cls(MEDCPT_ARTICLE, bodies)
    np.save(f"{OUT_DIR}/medcpt_docs.npy", doc_vectors)
    np.save(
        f"{OUT_DIR}/medcpt_queries.npy",
        encode_cls(MEDCPT_QUERY, question_list, max_length=QUERY_MAX_LENGTH),
    )
    print("MedCPT done", doc_vectors.shape, flush=True)

    # --- BGE-small: symmetric, mean-pooled via sentence-transformers -------
    from sentence_transformers import SentenceTransformer

    bge = SentenceTransformer(BGE_SMALL, device="cuda" if torch.cuda.is_available() else "cpu")
    bge.max_seq_length = MAX_LENGTH
    bge_docs = bge.encode(
        index_text, batch_size=BATCH_SIZE,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True,
    ).astype("float32")
    np.save(f"{OUT_DIR}/bge-small_docs.npy", bge_docs)
    np.save(
        f"{OUT_DIR}/bge-small_queries.npy",
        bge.encode(
            [BGE_QUERY_PREFIX + q for q in question_list], batch_size=BATCH_SIZE,
            normalize_embeddings=True, convert_to_numpy=True,
        ).astype("float32"),
    )
    print("BGE done", bge_docs.shape, flush=True)
    print(f"\nDownload {OUT_DIR} and run locally:\n"
          f"  python -m src.retrieval.gpu_export import --dir <downloaded folder>")


if __name__ == "__main__":
    main()
