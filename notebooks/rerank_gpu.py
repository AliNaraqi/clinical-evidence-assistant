"""Score (query, candidate) pairs with a cross-encoder on a free GPU.

Copy into a Kaggle/Colab notebook. Pairs with the local commands::

    python -m src.retrieval.gpu_export export-candidates --runs bm25_notitle --depth 50
    # ... run this script on the GPU ...
    python -m src.retrieval.gpu_export import-rerank --dir <downloaded folder>

Reranking is the most expensive step in the project -- 1,000 queries x 50
candidates is 50,000 forward passes *per first-stage configuration*, more than
encoding the whole index once. On a T4 it is a couple of minutes.
"""

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- paths: edit these two -------------------------------------------------
EXPORT_DIR = "/kaggle/input/clinical-evidence-gpu-export"   # holds candidates.parquet
OUT_DIR = "/kaggle/working/gpu_out"

MODEL = "ncbi/MedCPT-Cross-Encoder"   # or "BAAI/bge-reranker-base"
BATCH_SIZE = 64
MAX_LENGTH = 512


def score_pairs(model_name, queries, documents, batch_size=BATCH_SIZE):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()

    out = []
    total = len(queries)
    for start in range(0, total, batch_size):
        encoded = tokenizer(
            queries[start : start + batch_size],
            documents[start : start + batch_size],
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**encoded).logits
        # Single relevance logit for both MedCPT-Cross-Encoder and
        # bge-reranker-base; take the last column rather than assuming (n, 1).
        scores = logits[:, -1] if logits.ndim == 2 else logits.reshape(-1)
        out.append(scores.float().cpu().numpy())
        if start % (batch_size * 40) == 0:
            print(f"  {min(start + batch_size, total)}/{total}", flush=True)
    return np.concatenate(out).astype("float32")


def main():
    import os

    os.makedirs(OUT_DIR, exist_ok=True)
    candidates = pd.read_parquet(f"{EXPORT_DIR}/candidates.parquet")
    print(f"{len(candidates)} pairs across runs: {sorted(candidates.run_id.unique())}", flush=True)

    scores = score_pairs(
        MODEL,
        candidates["query"].tolist(),
        candidates["doc_text"].fillna("").tolist(),
    )
    assert len(scores) == len(candidates), "score/pair count mismatch"

    out = candidates[["run_id", "pubid", "doc_id", "first_stage_rank"]].copy()
    out["score"] = scores
    out.to_parquet(f"{OUT_DIR}/rerank_scores.parquet", index=False)
    print(f"\nwrote {OUT_DIR}/rerank_scores.parquet\n"
          f"Download it, then locally:\n"
          f"  python -m src.retrieval.gpu_export import-rerank --dir <downloaded folder>")


if __name__ == "__main__":
    main()
