"""End-to-end evaluation: retrieve -> gate -> generate -> verify (plan section 4).

    python3 -m src.eval.run_endtoend --limit 50 --model llama3.2:latest
    python3 -m src.eval.run_endtoend --limit 50 --conditions answerable unanswerable

Measures what the retrieval metrics cannot:

* **Answer accuracy** against PubMedQA's yes/no/maybe label, via the opt-in
  ``VERDICT:`` line.
* **Citation validity** -- the share of answers where every sentence is cited
  and no identifier was invented.
* **Citation precision** -- the share of sentences the cited text actually
  entails (NLI), which is the claim the project is really making.
* **Abstention behaviour under both conditions** -- answering when the evidence
  is there, declining when it is not.

Generation dominates the runtime (roughly a minute per answer on CPU), so
``--limit`` is expected rather than exceptional; results are written per answer
so a run can be stopped and resumed.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from src.abstention.dataset import load_neighbour_map
from src.abstention.features import FEATURE_NAMES, build_feature_frame, score_features
from src.abstention.gate import AbstentionGate, risk_coverage_curve, select_threshold
from src.config import REPORTS_DIR, load_config
from src.eval.run_retrieval import RUNS_DIR
from src.generation.answer import answer_question, sources_from_docs
from src.generation.llm import build_llm
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_collection, load_questions

log = logging.getLogger(__name__)

OUT_PARQUET = REPORTS_DIR / "endtoend_answers.parquet"
OUT_MD = REPORTS_DIR / "endtoend.md"


def fit_gate(cfg, run_id: str, max_risk: float) -> AbstentionGate | None:
    from src.abstention.dataset import build_from_run

    path = RUNS_DIR / f"{run_id}.parquet"
    if not path.exists():
        log.warning("%s not found; running without a gate", path)
        return None
    examples = build_from_run(cfg, path, top_k=10)
    features = build_feature_frame(examples)
    labels = features["label"].to_numpy()
    gate = AbstentionGate(max_risk=max_risk, trained_on="eval").fit(features, labels)
    gate.threshold = select_threshold(
        risk_coverage_curve(labels, gate.predict_proba(features)), max_risk=max_risk
    )
    log.info("gate threshold %.3f", gate.threshold)
    return gate


def summarise(answers: pd.DataFrame) -> str:
    lines = [
        "# End-to-end evaluation",
        "",
        f"{len(answers)} answers over {answers['pubid'].nunique()} questions, "
        f"model `{answers['model'].iloc[0]}`, BM25 first stage on the evaluation index.",
        "",
        "`answerable` rows have the gold abstract in the index; `unanswerable` rows "
        "have it and its ELink neighbours removed, so abstaining is the correct "
        "behaviour.",
        "",
        "| Condition | n | Answered | Abstained | Fully cited | Invented citations | Verdict accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition, group in answers.groupby("condition"):
        answered = group[~group["abstained"]]
        graded = answered[answered["verdict"].notna() & answered["gold_label"].notna()]
        accuracy = (
            f"{(graded['verdict'] == graded['gold_label']).mean():.2f} (n={len(graded)})"
            if len(graded)
            else "-"
        )
        lines.append(
            f"| {condition} | {len(group)} | {(~group['abstained']).mean():.2f} "
            f"| {group['abstained'].mean():.2f} "
            f"| {answered['is_valid'].mean() if len(answered) else float('nan'):.2f} "
            f"| {(answered['n_unknown_citations'] > 0).mean() if len(answered) else float('nan'):.2f} "
            f"| {accuracy} |"
        )

    verified = answers[answers["citation_precision"].notna()]
    if len(verified):
        lines += [
            "",
            "## Citation precision (NLI)",
            "",
            f"Over {len(verified)} verified answers, the cited source entails "
            f"**{verified['citation_precision'].mean():.0%}** of sentences on average "
            f"({int(verified['n_contradicted'].sum())} sentences contradicted by their "
            "own citation).",
        ]
    lines += [
        "",
        f"Mean generation time: {answers['seconds'].mean():.1f}s per answer.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--model", default="llama3.2:latest")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--gate-run", default="bm25_notitle")
    parser.add_argument("--max-risk", type=float, default=0.10)
    parser.add_argument(
        "--conditions", nargs="+", default=["answerable", "unanswerable"],
        choices=["answerable", "unanswerable"],
    )
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip answers already written")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    collection = load_collection(cfg, "eval")
    doc_lookup = {
        r.doc_id: {"title": r.title, "text": r.text} for r in collection.docs.itertuples()
    }
    retriever = BM25Retriever().build(collection)
    questions = load_questions(cfg).head(args.limit)
    neighbours = load_neighbour_map(cfg)
    llm = build_llm(args.model)
    gate = None if args.no_gate else fit_gate(cfg, args.gate_run, args.max_risk)

    verifier = None
    if not args.no_verify:
        from src.verify.nli import NLIVerifier

        verifier = NLIVerifier()

    done: set[tuple[str, str]] = set()
    rows: list[dict] = []
    if args.resume and OUT_PARQUET.exists():
        previous = pd.read_parquet(OUT_PARQUET)
        rows = previous.to_dict("records")
        done = {(str(r["pubid"]), str(r["condition"])) for r in rows}
        log.info("resuming: %d answers already recorded", len(done))

    queries = questions["question"].tolist()
    ids, scores = retriever.search(queries, top_k=100)

    total = len(questions) * len(args.conditions)
    started = time.time()
    for i, record in enumerate(questions.itertuples()):
        pubid = str(record.pubid)
        gold = str(record.gold_doc_id)
        ranked = [str(d) for d in ids[i]]
        ranked_scores = [float(s) for s in scores[i]]

        for condition in args.conditions:
            if (pubid, condition) in done:
                continue
            if condition == "answerable":
                kept = list(zip(ranked, ranked_scores))
            else:
                strip = {gold} | neighbours.get(pubid, set())
                kept = [(d, s) for d, s in zip(ranked, ranked_scores) if d not in strip]

            head_ids = [d for d, _ in kept[: args.top_k]]
            head_scores = [s for _, s in kept[: args.top_k]]

            probability = None
            if gate is not None:
                frame = pd.DataFrame([score_features(head_scores, depth_available=len(kept))])
                probability = float(gate.predict_proba(frame[FEATURE_NAMES])[0])

            if gate is not None and probability < gate.threshold:
                rows.append(
                    {
                        "pubid": pubid, "condition": condition, "question": record.question,
                        "gold_label": record.final_decision, "gold_doc_id": gold,
                        "answered": False, "abstained": True, "is_valid": True,
                        "gated_out": True, "p_answerable": probability,
                        "verdict": None, "text": "INSUFFICIENT_EVIDENCE",
                        "n_sentences": 0, "n_uncited_sentences": 0, "n_unknown_citations": 0,
                        "citation_precision": None, "n_contradicted": 0,
                        "model": llm.name, "seconds": 0.0,
                        "retrieved": head_ids, "gold_retrieved": gold in head_ids,
                    }
                )
                continue

            sources = sources_from_docs(head_ids, doc_lookup)
            answer = answer_question(llm, record.question, sources, require_verdict=True)

            precision = contradicted = None
            if verifier is not None and answer.sentences:
                verdict = verifier.verify_answer(
                    answer.sentences,
                    {d: doc_lookup.get(d, {}).get("text", "") for d in answer.cited_doc_ids},
                )
                precision = verdict.citation_precision
                contradicted = verdict.n_contradicted

            rows.append(
                {
                    "pubid": pubid, "condition": condition, "question": record.question,
                    "gold_label": record.final_decision, "gold_doc_id": gold,
                    "answered": not answer.abstained, "abstained": answer.abstained,
                    "is_valid": answer.is_valid, "gated_out": False,
                    "p_answerable": probability, "verdict": answer.verdict,
                    "text": answer.text, "n_sentences": answer.n_sentences,
                    "n_uncited_sentences": answer.n_uncited_sentences,
                    "n_unknown_citations": len(answer.unknown_citations),
                    "citation_precision": precision,
                    "n_contradicted": contradicted or 0,
                    "model": answer.model, "seconds": answer.seconds,
                    "retrieved": head_ids, "gold_retrieved": gold in head_ids,
                }
            )

            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(OUT_PARQUET, index=False)
            elapsed = time.time() - started
            log.info(
                "[%d/%d] %s/%s answered=%s valid=%s verdict=%s (%.0fs, ~%.0f min left)",
                len(rows), total, pubid, condition, not answer.abstained,
                answer.is_valid, answer.verdict, answer.seconds,
                (total - len(rows)) * (elapsed / max(1, len(rows))) / 60,
            )

    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT_PARQUET, index=False)
    OUT_MD.write_text(summarise(frame))
    print("\n" + summarise(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
