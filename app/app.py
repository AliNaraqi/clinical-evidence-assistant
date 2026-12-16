"""Gradio demo for the clinical evidence assistant.

    python3 -m app.app                       # BM25 + llama3.1:8b, app corpus
    python3 -m app.app --collection eval     # the evaluation index instead
    python3 -m app.app --no-verify           # skip NLI (much faster on CPU)

Defaults to BM25 over the T2DM application corpus: it indexes in ~15 seconds
with no GPU, where the dense index needs an encode pass first. The demo shows
the retrieved evidence, the gate's probability, the cited answer, and the
verifier's per-sentence verdict -- the abstention and the verification are the
point of the project, so they are on screen rather than hidden behind the text.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.config import load_config
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_collection

log = logging.getLogger(__name__)

DISCLAIMER = """\
### Clinical Evidence Assistant

Every sentence is cited to a PubMed abstract or a Health Canada product \
monograph. When the retrieved evidence is too weak, the system answers \
**INSUFFICIENT_EVIDENCE** instead of guessing.

> **Not medical advice.** A research project, not a clinical tool. It does not \
provide diagnosis, patient-specific guidance, or dosing recommendations.\
"""


def build_pipeline(args):
    from src.pipeline import EvidencePipeline

    cfg = load_config(args.config)
    collection = load_collection(cfg, args.collection)
    doc_lookup = {
        record.doc_id: {"title": record.title, "text": record.text}
        for record in collection.docs.itertuples()
    }
    retriever = BM25Retriever().build(collection)

    llm = None
    if not args.no_llm:
        from src.generation.llm import build_llm

        llm = build_llm(args.model)

    gate = None
    if not args.no_gate:
        gate = _train_gate(cfg, args)
        if gate is not None and gate.trained_on != args.collection:
            log.warning(
                "the gate is fitted to the %r index; run with --collection %s to use it, "
                "or --no-gate to silence this.", gate.trained_on, gate.trained_on,
            )

    verifier = None
    if not args.no_verify:
        from src.verify.nli import NLIVerifier

        verifier = NLIVerifier()

    return EvidencePipeline(
        retriever=retriever,
        doc_lookup=doc_lookup,
        llm=llm,
        gate=gate,
        verifier=verifier,
        top_k=args.top_k,
        collection_name=args.collection,
    )


def _train_gate(cfg, args):
    """Fit the gate on the saved benchmark, so the demo uses a real threshold."""
    from src.abstention.dataset import build_from_run
    from src.abstention.features import build_feature_frame
    from src.abstention.gate import AbstentionGate, risk_coverage_curve, select_threshold
    from src.eval.run_retrieval import RUNS_DIR

    run_path = RUNS_DIR / f"{args.gate_run}.parquet"
    if not run_path.exists():
        log.warning("%s not found; running without an abstention gate", run_path)
        return None

    examples = build_from_run(cfg, run_path, top_k=10)
    features = build_feature_frame(examples)
    labels = features["label"].to_numpy()
    # The benchmark is built from an eval-index run, so the gate belongs to it.
    gate = AbstentionGate(max_risk=args.max_risk, trained_on="eval").fit(features, labels)
    curve = risk_coverage_curve(labels, gate.predict_proba(features))
    gate.threshold = select_threshold(curve, max_risk=args.max_risk)
    log.info("gate threshold %.3f (risk budget %.2f)", gate.threshold, args.max_risk)
    return gate


def _format_sources(retrieved: list[dict]) -> str:
    if not retrieved:
        return "_nothing retrieved_"
    rows = ["| # | Source | Score | Title |", "|---|---|---|---|"]
    for i, record in enumerate(retrieved, start=1):
        doc_id = record["doc_id"]
        link = (
            f"[PMID:{doc_id}](https://pubmed.ncbi.nlm.nih.gov/{doc_id}/)"
            if not doc_id.startswith("HCPM:")
            else f"`{doc_id}`"
        )
        title = (record.get("title") or "").replace("|", "/")[:90]
        rows.append(f"| {i} | {link} | {record['score']:.2f} | {title} |")
    return "\n".join(rows)


def _format_verification(result) -> str:
    if not result.verification:
        return "_verification not run_"
    icons = {"entailment": "supported", "neutral": "UNSUPPORTED", "contradiction": "CONTRADICTED"}
    rows = ["| Sentence | Verdict | Entailment | Cites |", "|---|---|---|---|"]
    for record in result.verification:
        sentence = record["sentence"].replace("|", "/")[:110]
        rows.append(
            f"| {sentence} | **{icons.get(record['label'], record['label'])}** "
            f"| {record['entailment']:.3f} | {', '.join(record['citations']) or '-'} |"
        )
    if result.citation_precision is not None:
        rows.append("")
        rows.append(f"**Citation precision: {result.citation_precision:.0%}** "
                    "(share of sentences the cited text actually entails)")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/t2dm.yaml")
    parser.add_argument("--collection", choices=["app", "eval"], default="app")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--gate-run", default="bm25_notitle")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-risk", type=float, default=0.10)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    import gradio as gr

    pipeline = build_pipeline(args)

    def respond(question: str):
        if not (question or "").strip():
            return "_ask a question_", "", ""
        result = pipeline.answer(question)
        header = f"### Answer\n\n{result.answer_text}\n"
        if result.p_answerable is not None:
            header += f"\n*Gate: p(answerable) = {result.p_answerable:.2f}*"
        if result.abstain_reason:
            header += f"\n\n> Abstained because {result.abstain_reason}."
        header += f"\n\n*{result.seconds:.1f}s*"
        return header, _format_sources(result.retrieved), _format_verification(result)

    with gr.Blocks(title="Clinical Evidence Assistant") as demo:
        gr.Markdown(DISCLAIMER)
        with gr.Row():
            question_box = gr.Textbox(
                label="Clinical question",
                placeholder="Does empagliflozin reduce cardiovascular death in type 2 diabetes?",
                lines=2,
                scale=4,
            )
            submit = gr.Button("Ask", variant="primary", scale=1)
        answer_md = gr.Markdown(label="Answer")
        with gr.Accordion("Retrieved evidence", open=True):
            sources_md = gr.Markdown()
        with gr.Accordion("Citation verification (NLI)", open=True):
            verify_md = gr.Markdown()

        gr.Examples(
            examples=[
                "Does empagliflozin reduce cardiovascular death in type 2 diabetes?",
                "What are the contraindications for metformin?",
                "Is semaglutide associated with diabetic retinopathy progression?",
                "Does acupuncture cure type 2 diabetes?",
            ],
            inputs=question_box,
        )
        submit.click(respond, question_box, [answer_md, sources_md, verify_md])
        question_box.submit(respond, question_box, [answer_md, sources_md, verify_md])

    demo.launch(server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
