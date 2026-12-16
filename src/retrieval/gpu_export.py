"""Move encoding off this CPU and onto a free GPU, then bring the vectors back.

    python -m src.retrieval.gpu_export export          # -> data/interim/<d>/gpu_export/
    python -m src.retrieval.gpu_export import --dir ~/Downloads/gpu_out

Encoding 39,461 abstracts with MedCPT takes hours on four CPU cores and minutes
on a free Kaggle/Colab T4 (the plan's stated fallback). The same wall shows up
again for the week-3 cross-encoder reranker and the week-5 NLI verifier, so this
is a reusable bridge, not a one-off workaround.

The export is a self-contained bundle: document text, queries, and a manifest
carrying the collection fingerprint. ``import`` refuses vectors whose row count
or fingerprint does not match the collection they claim to describe -- silently
indexing misaligned embeddings would corrupt every metric downstream and look
like a bad model rather than a bad join.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.retrieval.corpus import load_collection, load_questions

log = logging.getLogger(__name__)

EXPORT_DIRNAME = "gpu_export"
MANIFEST_NAME = "manifest.json"
DOCS_NAME = "documents.parquet"
QUERIES_NAME = "queries.parquet"


def fingerprint(doc_ids: list[str], texts: list[str]) -> str:
    """Stable hash of the exact rows that were exported, in order."""
    digest = hashlib.sha256()
    digest.update(str(len(doc_ids)).encode())
    for doc_id, text in zip(doc_ids, texts):
        digest.update(doc_id.encode())
        digest.update(str(len(text)).encode())
    return digest.hexdigest()[:16]


def export(cfg: Config, include_title: bool = False) -> Path:
    collection = load_collection(cfg, "eval", include_title=include_title)
    questions = load_questions(cfg)

    out = cfg.interim_dir / EXPORT_DIRNAME
    out.mkdir(parents=True, exist_ok=True)

    texts = collection.index_text
    # Titles ship separately: MedCPT's article encoder takes (title, abstract)
    # as a sentence pair, so the GPU script needs them unconcatenated. The
    # concatenated index_text is NOT shipped -- it would duplicate every
    # abstract and roughly double an upload the user has to move by hand; the
    # GPU script rebuilds it from title/text and the manifest's include_title.
    pd.DataFrame(
        {
            "doc_id": collection.doc_ids,
            "title": collection.docs["title"].fillna("").tolist(),
            "text": collection.docs["text"].fillna("").tolist(),
        }
    ).to_parquet(out / DOCS_NAME, index=False, compression="zstd")

    pd.DataFrame(
        {"pubid": questions["pubid"], "question": questions["question"]}
    ).to_parquet(out / QUERIES_NAME, index=False)

    manifest = {
        "domain": cfg.domain,
        "collection": "eval",
        "include_title": include_title,
        "n_documents": len(collection),
        "n_queries": len(questions),
        "fingerprint": fingerprint(collection.doc_ids, texts),
        "encoders": ["medcpt", "bge-small"],
        "expected_outputs": [
            "medcpt_docs.npy", "medcpt_queries.npy",
            "bge-small_docs.npy", "bge-small_queries.npy",
        ],
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))

    log.info("exported %d documents + %d queries to %s", len(collection), len(questions), out)
    log.info("fingerprint %s", manifest["fingerprint"])
    return out


def import_vectors(cfg: Config, source: Path, include_title: bool = False) -> int:
    """Validate GPU-produced .npy files and install them into the cache."""
    manifest_path = cfg.interim_dir / EXPORT_DIRNAME / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing -- run `export` first")
    manifest = json.loads(manifest_path.read_text())

    collection = load_collection(cfg, "eval", include_title=include_title)
    current = fingerprint(collection.doc_ids, collection.index_text)
    if current != manifest["fingerprint"]:
        raise ValueError(
            f"collection fingerprint changed since export ({current} != "
            f"{manifest['fingerprint']}); re-export before importing"
        )

    cache_dir = cfg.interim_dir / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "with_title" if include_title else "no_title"

    installed = 0
    for encoder in manifest["encoders"]:
        doc_file = source / f"{encoder}_docs.npy"
        if not doc_file.exists():
            log.warning("%s not found in %s -- skipping %s", doc_file.name, source, encoder)
            continue
        vectors = np.load(doc_file)
        if vectors.shape[0] != manifest["n_documents"]:
            raise ValueError(
                f"{doc_file.name} has {vectors.shape[0]} rows but the collection has "
                f"{manifest['n_documents']} documents -- embeddings are misaligned"
            )
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            log.info("%s is not L2-normalised (median norm %.3f); normalising", doc_file.name, float(np.median(norms)))
            vectors = vectors / np.maximum(norms[:, None], 1e-12)
        destination = cache_dir / f"{encoder}_{suffix}.npy"
        np.save(destination, vectors.astype("float32"))
        log.info("installed %s -> %s", doc_file.name, destination)
        installed += 1

    if not installed:
        raise FileNotFoundError(f"no *_docs.npy files found in {source}")
    log.info("%d encoder(s) installed; now run `python -m src.eval.run_retrieval --retriever <name>`", installed)
    return installed


# --- reranking: ship candidate pairs out, bring scores back ----------------
CANDIDATES_NAME = "candidates.parquet"


def export_candidates(cfg: Config, run_ids: list[str], depth: int = 50) -> Path:
    """Export (query, candidate) pairs so a GPU can score them.

    Reranking 1,000 queries x 50 candidates is more compute than encoding the
    whole index, and it repeats per ablation row -- so the candidates go out
    with the document text already attached, letting the GPU script stay a
    single ``score_pairs`` loop with no project dependencies.
    """
    from src.eval.run_retrieval import RUNS_DIR

    collection = load_collection(cfg, "eval", include_title=False)
    doc_text = dict(zip(collection.doc_ids, collection.index_text))

    rows: list[dict[str, object]] = []
    for run_id in run_ids:
        path = RUNS_DIR / f"{run_id}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found -- run src.eval.run_retrieval first")
        run = pd.read_parquet(path)
        for _, record in run.iterrows():
            for rank, doc_id in enumerate(list(record["top_doc_ids"])[:depth], start=1):
                rows.append(
                    {
                        "run_id": run_id,
                        "pubid": record["pubid"],
                        "query": record["question"],
                        "doc_id": doc_id,
                        "first_stage_rank": rank,
                        "doc_text": doc_text.get(doc_id, ""),
                    }
                )

    out = cfg.interim_dir / EXPORT_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / CANDIDATES_NAME, index=False, compression="zstd")
    log.info(
        "exported %d (query, candidate) pairs from %d run(s) to %s",
        len(frame), len(run_ids), out / CANDIDATES_NAME,
    )
    return out / CANDIDATES_NAME


def import_rerank_scores(cfg: Config, source: Path, model: str = "medcpt-cross") -> list[str]:
    """Install GPU rerank scores as new run files, one per source run."""
    from src.eval.retrieval_metrics import gold_ranks
    from src.eval.run_retrieval import RUNS_DIR

    scored_path = source / "rerank_scores.parquet"
    if not scored_path.exists():
        raise FileNotFoundError(f"{scored_path} not found in {source}")
    scored = pd.read_parquet(scored_path)
    for column in ("run_id", "pubid", "doc_id", "score"):
        if column not in scored.columns:
            raise ValueError(f"rerank_scores.parquet is missing the {column!r} column")

    written: list[str] = []
    for run_id, group in scored.groupby("run_id"):
        original = pd.read_parquet(RUNS_DIR / f"{run_id}.parquet")
        by_question = {
            str(pubid): sub.sort_values("score", ascending=False)["doc_id"].tolist()
            for pubid, sub in group.groupby("pubid")
        }

        reranked: list[list[str]] = []
        for _, record in original.iterrows():
            head = by_question.get(str(record["pubid"]), [])
            # Anything the reranker did not see keeps first-stage order behind
            # the reranked head, so recall can only hold or improve.
            tail = [d for d in list(record["top_doc_ids"]) if d not in set(head)]
            reranked.append(head + tail)

        gold = original["gold_doc_id"].tolist()
        new_id = f"{run_id}+rerank-{model}"
        pd.DataFrame(
            {
                "pubid": original["pubid"],
                "question": original["question"],
                "gold_doc_id": gold,
                "gold_rank": gold_ranks(reranked, gold),
                "top_doc_ids": reranked,
            }
        ).to_parquet(RUNS_DIR / f"{new_id}.parquet", index=False)
        log.info("wrote reranked run %s", new_id)
        written.append(new_id)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "action",
        choices=["export", "import", "export-candidates", "import-rerank"],
    )
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--dir", default=None, help="for import: directory holding the GPU outputs")
    parser.add_argument("--runs", nargs="*", default=None, help="for export-candidates: run ids")
    parser.add_argument("--depth", type=int, default=50, help="candidates per query to rerank")
    parser.add_argument("--model", default="medcpt-cross", help="label for the rerank run id")
    parser.add_argument("--include-title", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    if args.action == "export":
        out = export(cfg, include_title=args.include_title)
        print(f"\nUpload these to Kaggle/Colab as a dataset, then run notebooks/encode_gpu.py:\n  {out}")
    elif args.action == "export-candidates":
        if not args.runs:
            parser.error("--runs is required for export-candidates")
        out = export_candidates(cfg, args.runs, depth=args.depth)
        print(f"\nUpload alongside the export, then run notebooks/rerank_gpu.py:\n  {out}")
    elif args.action == "import":
        if not args.dir:
            parser.error("--dir is required for import")
        import_vectors(cfg, Path(args.dir).expanduser(), include_title=args.include_title)
    else:
        if not args.dir:
            parser.error("--dir is required for import-rerank")
        written = import_rerank_scores(cfg, Path(args.dir).expanduser(), model=args.model)
        print("\nScore the reranked runs with:")
        for run_id in written:
            print(f"  python3 -m src.eval.run_fusion --runs {run_id} --run-id {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
