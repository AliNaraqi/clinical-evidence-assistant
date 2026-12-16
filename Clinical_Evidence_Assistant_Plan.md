---
title: "Clinical Evidence Assistant: Project Plan"
date: 2026-12-16
---

A citation-grounded RAG system over PubMed abstracts and Health Canada drug monographs that abstains when evidence is weak. Zero-cost build: free data, open-source models, free compute.

# 1. Goal and scope

- **Pitch:** Ask a clinical or drug question and get an answer where every sentence cites a PubMed abstract or Health Canada monograph. When the evidence isn't there, the system says "insufficient evidence" instead of guessing.
- **Domain:** Keep it narrow so evaluation stays meaningful, for example type 2 diabetes drugs or cardiovascular drugs.
- **Out of scope:** patient-specific advice, diagnosis, private or credentialed data (no MIMIC).
- **Success criteria** (set targets after a baseline):
  - Retrieval: Recall@10 and nDCG@10 on gold evidence
  - Answers: accuracy on PubMedQA-style yes/no/maybe questions
  - Citations: precision (each cited source supports its sentence) and recall
  - Abstention: AUROC for answerable vs unanswerable questions, plus a risk-coverage curve

# 2. Free stack

| Layer | Choice | Notes |
|---|---|---|
| Corpus | PubMed abstracts (NCBI E-utilities) + Health Canada Drug Product Database monographs | Both free; a free NCBI API key raises the rate limit |
| Eval set | PubMedQA labeled split (HF: qiaojin/PubMedQA, config pqa_labeled, 1,000 questions) | Yes/no/maybe questions with gold abstracts |
| Sparse retrieval | bm25s or rank_bm25 | Fast, CPU only |
| Dense retrieval | MedCPT encoders (ncbi/MedCPT-Query-Encoder, ncbi/MedCPT-Article-Encoder); baseline BGE-small | MedCPT was trained on PubMed search logs |
| Vector store | FAISS | |
| Reranker | ncbi/MedCPT-Cross-Encoder or BAAI/bge-reranker-base | Rerank top 50 only |
| LLM | Ollama locally (Qwen2.5 7B or Llama 3.1 8B, 4-bit) | Kaggle or Colab GPU if the laptop is slow |
| Eval / tracking | Own metric code + RAGAS (local judge) + MLflow local | No paid judge API |
| Demo | Gradio on Hugging Face Spaces (free CPU) | See risks section |

**Caveats:** Free LLM API tiers (Groq, Gemini AI Studio) exist, but limits and data terms change, so keep the local model as the default. Kaggle's free GPU quota is roughly 30 hours a week; check the current limit.

# 3. Architecture

1. **Ingestion:** fetch abstracts, clean, keep PMID, title, year, publication type and MeSH terms as metadata, store as Parquet.
2. **Monographs:** download PDFs, extract text (PyMuPDF), chunk by section (Indications, Contraindications, Dosage, Warnings).
3. **Chunking:** one abstract per chunk; monograph sections split at about 300-400 tokens with overlap.
4. **Hybrid retrieval:** BM25 top-100 + dense top-100, reciprocal rank fusion, cross-encoder rerank, keep top 5-8.
5. **Generation:** prompt forces sentence-level citations like [PMID:12345] and allows an INSUFFICIENT_EVIDENCE output.
6. **Abstention gate** (core data science piece): train a logistic regression or gradient boosting classifier on:
    - top-1 reranker score and the gap between top-1 and top-5 scores
    - number of documents above a score threshold
    - LLM self-reported confidence or token log-probabilities
    - NLI entailment score between answer and cited text

    Calibrate it (Platt or isotonic) and pick the operating threshold from the risk-coverage curve.
7. **Citation verifier:** an NLI model (for example a DeBERTa MNLI checkpoint) checks each answer sentence against its cited chunk and flags or drops unsupported sentences.

# 4. Evaluation design

- **Answerable set:** PubMedQA questions with their gold abstracts indexed among 20k-50k distractor abstracts from the same domain.
- **Unanswerable set** (what makes the project stand out): the same questions with the gold abstract and near-duplicates removed from the index. The correct behavior is to abstain. This gives a clean, labeled abstention benchmark for free.
- **Ablation table** (centerpiece of the README):
  - BM25 only vs dense only vs hybrid vs hybrid + rerank
  - BGE vs MedCPT embeddings
  - with vs without the abstention gate; with vs without the citation verifier
- **Cost metrics:** latency and memory per configuration.
- **Manual audit:** hand-grade 50 answers for citation support, compare with the automatic metrics and report the agreement rate.

# 5. Six-week timeline (about 8-10 hours a week)

| Week | Deliverable |
|---|---|
| 1 | Pick domain; ingestion scripts for PubMed and monographs; corpus in Parquet; repo skeleton |
| 2 | BM25 + dense + FAISS indexes; retrieval evaluation (Recall@k, nDCG) on PubMedQA; first ablation numbers |
| 3 | Reranker + hybrid fusion; LLM generation with citations via Ollama; end-to-end baseline |
| 4 | Build unanswerable set; train and calibrate abstention gate; risk-coverage curve |
| 5 | NLI citation verifier; full ablation run in MLflow; 50-answer manual audit |
| 6 | Gradio demo; README with results tables and charts; write-up of what failed; deploy |

# 6. Repo structure

- `data/`: scripts only; document how to rebuild, don't commit raw data
- `src/ingest`, `src/retrieval`, `src/generation`, `src/abstention`, `src/verify`, `src/eval`
- `configs/`: one YAML per experiment
- `notebooks/`: EDA and error analysis
- `app/`: Gradio
- `reports/`: ablation tables, risk-coverage plot, failure examples
- `README.md`: architecture diagram, results, limitations, "not medical advice" disclaimer

# 7. Resume bullet (fill in real numbers at the end)

> Built a citation-grounded clinical RAG system over ~XXk PubMed abstracts and Health Canada monographs using hybrid BM25 + MedCPT retrieval and cross-encoder reranking. Improved Recall@10 from X to Y. Designed a calibrated abstention model (AUROC Z) and NLI citation verifier, cutting unsupported claims by W%.

# 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Free HF CPU Space can't run a 7-8B model at usable speed | Small model (Qwen2.5 1.5B) in the demo with results reported from the 7B run; or a recorded demo video; or a free API tier for the demo only |
| PubMedQA questions come with long-form context, so the task may be easier than real-world use | State it in the limitations section |
| NCBI rate limits | Free API key, cache everything, batch requests |
| Licensing | Abstracts are fine for research use; don't redistribute full texts, link by PMID |
| Scope creep | No multi-agent features or fine-tuning until week 6 is done |

# 9. Next step

Write the week 1 code: PubMed ingestion via E-utilities into Parquet, plus the PubMedQA loader.
