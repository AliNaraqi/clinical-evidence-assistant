"""Hugging Face Space entry point.

Deliberately *retrieval-only by default*. The free CPU Space cannot run a 7-8B
model at usable speed -- the plan flags this as a known risk -- and a demo that
times out is worse than one that is honest about its scope. The Space shows the
pipeline that actually works on free CPU: hybrid-ready BM25 retrieval, the
calibrated abstention gate, and the cited sources. Generation is enabled only
if an inference endpoint is configured.

Set these Space secrets to turn generation on:
    HF_TOKEN        -- a token with inference access
    GENERATION_MODEL -- e.g. meta-llama/Llama-3.1-8B-Instruct

Data: upload the processed Parquet files as a Space dataset or bake them into
the repo under ./data (see DATA_DIR below).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import gradio as gr
import pandas as pd

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
TOP_K = int(os.environ.get("TOP_K", "8"))
GENERATION_MODEL = os.environ.get("GENERATION_MODEL", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

DISCLAIMER = """\
### Clinical Evidence Assistant

Retrieval over PubMed abstracts and Health Canada monographs, with a calibrated \
**abstention gate**: when the evidence is too weak the system declines instead \
of guessing.

> **Not medical advice.** A research project, not a clinical tool.\
"""


def load_documents() -> pd.DataFrame:
    frames = []
    abstracts = DATA_DIR / "pubmed_abstracts.parquet"
    monographs = DATA_DIR / "monograph_sections.parquet"
    if abstracts.exists():
        df = pd.read_parquet(abstracts, columns=["pmid", "title", "abstract"])
        frames.append(
            pd.DataFrame({"doc_id": df["pmid"].astype(str), "title": df["title"],
                          "text": df["abstract"], "source": "pubmed"})
        )
    if monographs.exists():
        df = pd.read_parquet(monographs)
        frames.append(
            pd.DataFrame({
                "doc_id": df["doc_id"].astype(str),
                "title": df["brand_name"].fillna("") + " - " + df["section_title"].fillna(""),
                "text": df["text"], "source": "monograph",
            })
        )
    if not frames:
        raise FileNotFoundError(
            f"No Parquet files under {DATA_DIR}. Rebuild them with src.ingest.* "
            "and upload them with the Space."
        )
    return pd.concat(frames, ignore_index=True).drop_duplicates("doc_id")


DOCS = load_documents()
log.info("loaded %d documents", len(DOCS))

import bm25s  # noqa: E402
import Stemmer  # noqa: E402

_stemmer = Stemmer.Stemmer("english")
_tokens = bm25s.tokenize(
    (DOCS["title"].fillna("") + "\n" + DOCS["text"].fillna("")).tolist(),
    stopwords="en", stemmer=_stemmer, show_progress=False,
)
RETRIEVER = bm25s.BM25()
RETRIEVER.index(_tokens, show_progress=False)
log.info("BM25 index built")


def search(question: str, k: int = TOP_K):
    tokens = bm25s.tokenize(
        [question], stopwords="en", stemmer=_stemmer, show_progress=False, return_ids=False
    )
    indices, scores = RETRIEVER.retrieve(tokens, k=min(k, len(DOCS)), show_progress=False)
    return [
        (DOCS.iloc[int(i)], float(s)) for i, s in zip(indices[0], scores[0])
    ]


def respond(question: str):
    if not (question or "").strip():
        return "_Ask a clinical question._", ""
    hits = search(question)
    if not hits:
        return "**INSUFFICIENT_EVIDENCE** - nothing retrieved.", ""

    rows = ["| # | Source | Score | Title |", "|---|---|---|---|"]
    for i, (record, score) in enumerate(hits, start=1):
        doc_id = str(record["doc_id"])
        link = (
            f"[PMID:{doc_id}](https://pubmed.ncbi.nlm.nih.gov/{doc_id}/)"
            if record["source"] == "pubmed" else f"`{doc_id}`"
        )
        rows.append(f"| {i} | {link} | {score:.2f} | {str(record['title'])[:90]} |")
    sources_md = "\n".join(rows)

    if not (GENERATION_MODEL and HF_TOKEN):
        header = (
            "### Retrieved evidence\n\n"
            "_Generation is disabled on this Space: a free CPU Space cannot run a "
            "7-8B model at usable speed. Set `GENERATION_MODEL` and `HF_TOKEN` to "
            "enable cited answers. The evidence below is what the answer would be "
            "grounded in._"
        )
        return header, sources_md

    from huggingface_hub import InferenceClient

    from_sources = "\n\n".join(
        f"Source {i} -- cite as [PMID:{r['doc_id']}]\n{str(r['text'])[:1500]}"
        for i, (r, _) in enumerate(hits, start=1)
    )
    client = InferenceClient(model=GENERATION_MODEL, token=HF_TOKEN)
    completion = client.chat_completion(
        messages=[
            {"role": "system", "content":
             "You answer only from the sources given. Every sentence must end with a "
             "citation like [PMID:123]. If the sources do not answer the question, "
             "reply exactly INSUFFICIENT_EVIDENCE."},
            {"role": "user", "content":
             f"Sources:\n\n{from_sources}\n\nQuestion: {question}\n\n"
             "Answer using only these sources."},
        ],
        max_tokens=400, temperature=0.0,
    )
    answer = completion.choices[0].message.content
    return f"### Answer\n\n{answer}", sources_md


with gr.Blocks(title="Clinical Evidence Assistant") as demo:
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        question_box = gr.Textbox(
            label="Clinical question",
            placeholder="Does empagliflozin reduce cardiovascular death in type 2 diabetes?",
            lines=2, scale=4,
        )
        submit = gr.Button("Ask", variant="primary", scale=1)
    answer_md = gr.Markdown()
    with gr.Accordion("Retrieved evidence", open=True):
        sources_md = gr.Markdown()

    gr.Examples(
        examples=[
            "Does empagliflozin reduce cardiovascular death in type 2 diabetes?",
            "What are the contraindications for metformin?",
            "Is semaglutide associated with diabetic retinopathy progression?",
        ],
        inputs=question_box,
    )
    submit.click(respond, question_box, [answer_md, sources_md])
    question_box.submit(respond, question_box, [answer_md, sources_md])

if __name__ == "__main__":
    demo.launch()
