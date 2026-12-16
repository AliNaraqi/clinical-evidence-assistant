"""Build the manual audit sheet and score it (plan section 4, week 5).

    python3 -m src.eval.make_audit build --n 50     # -> reports/audit_sheet.csv
    python3 -m src.eval.make_audit score            # after filling the sheet in

The plan asks for 50 hand-graded answers compared against the automatic
metrics, reporting the agreement rate. That comparison is the only evidence
that the NLI verifier measures what it claims to: if a human and the verifier
disagree on half the sentences, the reported citation precision is decoration.

The sheet is one row per *sentence*, not per answer, because that is the unit
the verifier judges. ``human_label`` is left blank for the grader to fill with
``supported`` / ``unsupported`` / ``contradicted``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR, load_config
from src.retrieval.corpus import load_collection

log = logging.getLogger(__name__)

ANSWERS = REPORTS_DIR / "endtoend_answers.parquet"
SHEET = REPORTS_DIR / "audit_sheet.csv"
RESULT = REPORTS_DIR / "audit_agreement.md"
HUMAN_LABELS = ("supported", "unsupported", "contradicted")


def build(cfg, n: int, seed: int) -> Path:
    if not ANSWERS.exists():
        raise FileNotFoundError(f"{ANSWERS} not found -- run src.eval.run_endtoend first")
    answers = pd.read_parquet(ANSWERS)
    answered = answers[~answers["abstained"]].copy()
    if answered.empty:
        raise ValueError("no non-abstained answers to audit yet")

    sample = answered.sample(min(n, len(answered)), random_state=seed)
    collection = load_collection(cfg, "eval")
    doc_text = dict(zip(collection.doc_ids, collection.index_text))

    from src.generation.citations import parse_answer

    rows = []
    for record in sample.itertuples():
        parsed = parse_answer(record.text, allowed_doc_ids=set(record.retrieved))
        for i, sentence in enumerate(parsed.sentences):
            cited = sentence.citations[0] if sentence.citations else ""
            rows.append(
                {
                    "pubid": record.pubid,
                    "condition": record.condition,
                    "sentence_idx": i,
                    "sentence": sentence.text,
                    "cited_doc_id": cited,
                    # The grader needs the evidence in front of them, not a link.
                    "cited_text": doc_text.get(cited, "")[:1200],
                    "auto_label": "",           # filled by score() from the verifier
                    "human_label": "",          # supported | unsupported | contradicted
                    "notes": "",
                }
            )

    sheet = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(SHEET, index=False)
    log.info(
        "wrote %s: %d sentences from %d answers -- fill in 'human_label' "
        "(%s), then run `make_audit score`",
        SHEET, len(sheet), len(sample), " / ".join(HUMAN_LABELS),
    )
    return SHEET


def score(cfg) -> Path:
    if not SHEET.exists():
        raise FileNotFoundError(f"{SHEET} not found -- run `make_audit build` first")
    # dtype=str throughout: PMIDs are numeric strings, and pandas would read
    # "16418930" back as 16418930.0, which then matches no document.
    sheet = pd.read_csv(SHEET, dtype=str).fillna("")
    graded = sheet[sheet["human_label"].str.strip().str.lower().isin(HUMAN_LABELS)].copy()
    if graded.empty:
        raise ValueError(
            f"no rows in {SHEET} have a human_label yet -- fill the column with "
            f"{' / '.join(HUMAN_LABELS)}"
        )
    graded["human_label"] = graded["human_label"].str.strip().str.lower()

    from src.verify.nli import NLIVerifier

    verifier = NLIVerifier()
    mapping = {"entailment": "supported", "neutral": "unsupported", "contradiction": "contradicted"}
    auto = []
    for record in graded.itertuples():
        cited = str(record.cited_doc_id)
        verdict = verifier.verify_sentence(
            str(record.sentence), {cited: str(record.cited_text)} if cited else {}
        )
        auto.append(mapping[verdict.label])
    graded["auto_label"] = auto

    agreement = float((graded["auto_label"] == graded["human_label"]).mean())
    binary = float(
        ((graded["auto_label"] == "supported") == (graded["human_label"] == "supported")).mean()
    )
    confusion = pd.crosstab(graded["human_label"], graded["auto_label"])

    lines = [
        "# Manual audit: human vs NLI verifier",
        "",
        f"{len(graded)} hand-graded sentences.",
        "",
        f"- **Exact agreement (3-way): {agreement:.0%}**",
        f"- **Agreement on supported vs not (binary): {binary:.0%}**",
        "",
        "## Confusion (rows = human, columns = verifier)",
        "",
        confusion.to_markdown(),
        "",
        "A verifier that disagrees with a careful reader is not a measurement, "
        "so this number bounds how much the reported citation precision is worth.",
        "",
    ]
    RESULT.write_text("\n".join(lines))
    graded.to_csv(SHEET, index=False)
    log.info("wrote %s (3-way agreement %.0f%%)", RESULT, 100 * agreement)
    print("\n".join(lines))
    return RESULT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["build", "score"])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cfg = load_config(args.config)
    if args.action == "build":
        build(cfg, args.n, args.seed)
    else:
        score(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
