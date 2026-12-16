# Clinical Evidence Assistant

A citation-grounded RAG system over PubMed abstracts and Health Canada product
monographs that **abstains when the evidence isn't there**. Every answer
sentence carries a citation; when retrieval comes up short, the system says
`INSUFFICIENT_EVIDENCE` instead of guessing.

> **Not medical advice.** This is a research and portfolio project. It does not
> provide patient-specific guidance, diagnosis, or treatment recommendations.

See [the project plan](Clinical_Evidence_Assistant_Plan.md) for the full
six-week design.

**Status.** All six weeks of code are built and tested (154 tests). The
sparse-retrieval, abstention and verification results below are measured. The
**dense-retrieval numbers are not yet filled in** — encoding the index needs a
GPU pass (see *Encoding on a free GPU*), and the hybrid and rerank rows depend
on them.

## What exists now

| Component | Status |
|---|---|
| PubMed corpus ingestion (E-utilities → Parquet) | done |
| Health Canada monograph ingestion (DPD → PDF → sections) | done |
| PubMedQA evaluation set loader | done |
| Gold-neighbour distractor pool (ELink) | done |
| BM25 sparse retrieval + Recall@k / nDCG@k evaluation | **measured** |
| Dense retrieval (BGE-small, MedCPT) + FAISS | code done, **needs a GPU encode pass** |
| Hybrid fusion (RRF) + cross-encoder reranker | code done, awaiting dense vectors |
| Citation-grounded generation (Ollama) | **working end to end** |
| Abstention gate + risk-coverage | **measured: AUROC 0.855** |
| NLI citation verifier | **working end to end** |
| Gradio demo | built |
| End-to-end evaluation + manual-audit scaffold | built, **partial run** |
| Report figures | **generated** |
| Hugging Face Space | files ready, not deployed |

Built so far:

- **Evaluation index: 39,461 abstracts** — 1,000 PubMedQA gold articles plus
  38,461 gold-neighbour distractors. Every question has its gold abstract in the
  index and at least 25 topically adjacent distractors (median 40).
- **Application corpus: 29,674 T2DM abstracts** (2000–2026, 2,896 journals) and
  **51 Health Canada monographs → 775 sections**, all 51 carrying indications,
  contraindications, dosage, warnings and adverse reactions.

## Quick start

```bash
make test          # 154 tests, no network or model downloads
make data          # rebuild every corpus from the APIs (~15 min, cached)
make retrieval     # BM25 runs + the title-leak measurement
make abstention    # gate, risk-coverage, figures
make reports       # regenerate tables and plots
make demo          # Gradio UI
```

`make all` chains data → retrieval → abstention → reports. Dense retrieval is
deliberately **not** in it: encoding the 39k-document index takes hours on CPU,
so it goes through `make gpu-export` / `make gpu-import` (see *Encoding on a
free GPU*).

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Set a free [NCBI API key](https://www.ncbi.nlm.nih.gov/account/) to lift the
rate limit from 3 to 10 requests/second (optional but ~4x faster):

```bash
export NCBI_API_KEY=your_key_here
export NCBI_EMAIL=you@example.com
```

> On macOS x86_64, `pip install PyMuPDF` may try to build MuPDF from source and
> fail. `pip install "PyMuPDF==1.24.14"` installs a prebuilt wheel.

## Rebuilding the data

No corpus files are committed — `data/` holds scripts and `.gitkeep` only.
Rebuild everything from scratch with:

```bash
python3 -m src.ingest.pubmed --config configs/t2dm.yaml
python3 -m src.ingest.pubmedqa --config configs/t2dm.yaml --fetch-gold-abstracts
python3 -m src.ingest.neighbors --config configs/t2dm.yaml   # needs pubmedqa first
python3 -m src.ingest.health_canada --config configs/t2dm.yaml
```

Add `--limit 500` (PubMed) or `--max-monographs 5` (Health Canada) for a fast
smoke test. Every network response is cached under `data/raw/<domain>/`, so
re-running a parse costs no API calls.

### Outputs

| File | Rows | Contents |
|---|---|---|
| `pubmed_abstracts.parquet` | 29,674 | `pmid`, `title`, `abstract`, `journal`, `year`, `publication_types`, `mesh_terms`, `doi` |
| `pubmedqa_questions.parquet` | 1,000 | `pubid`, `question`, `final_decision` (yes/no/maybe), `long_answer`, `gold_abstract` |
| `pubmedqa_gold_contexts.parquet` | 3,358 | one row per gold abstract section — the evidence retrieval is scored against |
| `pubmedqa_gold_abstracts.parquet` | 1,000 | gold articles in the *corpus* schema, so they concatenate into the index |
| `neighbor_links.parquet` | 39,931 | `pubid` → `neighbor_pmid`, `rank` — which distractor came from which gold article |
| `neighbor_abstracts.parquet` | 38,461 | neighbour articles in the corpus schema, ready to concatenate into the index |
| `monograph_sections.parquet` | 775 | `brand_name`, `section_title`, `canonical_section`, `text`, `source_url` |

## Evaluation corpus design

PubMedQA's labeled split spans all of biomedicine: of its 1,000 questions, 53
mention any antidiabetic term, **30 carry a diabetes MeSH term**, and 23 are
diabetes *and* drug therapy. So the plan's original design — gold abstracts
indexed among same-domain distractors — would either shrink the question set to
~30 (no statistical power for Recall@10, nDCG@10, or abstention AUROC) or leave
each gold abstract as the only article on its subject in the index, which
flatters retrieval badly.

Instead, the distractor pool is built from **each gold article's own PubMed
neighbourhood** (`src/ingest/neighbors.py`, ELink `pubmed_pubmed`, 40 per gold
article). Every question then competes against ~40 topically adjacent articles,
all 1,000 questions stay in play, and the pool lands in the plan's 20k–50k
range. `neighbor_links.parquet` records which distractor came from which gold
article, which is what week 4 needs to build the *unanswerable* set: removing a
gold abstract is not enough if its near-duplicates remain.

The T2DM corpus and the Health Canada monographs remain the **application**
corpus — what the Gradio demo answers from, and where drug questions have
monograph-grounded answers.

`pubid` in PubMedQA is the source article's PMID. Verified against live PubMed:
19 of 20 sampled gold abstracts match the fetched abstract text exactly, the
20th differing only because PubMedQA omits the AIM section. The whole
answerable/unanswerable split rests on this.

## Retrieval results

Full table: [`reports/retrieval_ablation.md`](reports/retrieval_ablation.md),
regenerated with `python3 -m src.eval.make_report`.

```bash
python3 -m src.eval.run_retrieval --retriever bm25
python3 -m src.eval.run_retrieval --retriever bge-small
python3 -m src.eval.run_retrieval --retriever medcpt
python3 -m src.eval.make_report
```

### Encoding on a free GPU

Dense encoding is the bottleneck on a CPU-only machine: BGE-small needs over an
hour for the 39,461-document index on four cores, and MedCPT (BERT-base) is
~3.3x that. The same wall returns for the week-3 cross-encoder reranker
(1,000 queries x 50 candidates **per ablation row**) and the week-5 NLI
verifier, so the project ships a bridge to free Kaggle/Colab GPU instead of
absorbing it repeatedly:

```bash
# 1. embeddings
python3 -m src.retrieval.gpu_export export          # -> 27 MB bundle
# upload to Kaggle (private dataset) or Colab, run notebooks/encode_gpu.py  (~2-4 min on a T4)
python3 -m src.retrieval.gpu_export import --dir ~/Downloads/gpu_out
python3 -m src.eval.run_retrieval --retriever medcpt   # reuses the imported vectors

# 2. reranking (the bigger cost: 50k pairs per first-stage configuration)
python3 -m src.eval.run_fusion --runs bm25_notitle medcpt_notitle   # hybrid, no GPU needed
python3 -m src.retrieval.gpu_export export-candidates --runs bm25_notitle --depth 50
# ... run notebooks/rerank_gpu.py on the GPU ...
python3 -m src.retrieval.gpu_export import-rerank --dir ~/Downloads/gpu_out
```

Fusion is deliberately free: `src.eval.run_fusion` operates on the saved
per-query run files, so a hybrid configuration costs no encoding at all.

Nothing here is paid: Kaggle's free tier covers ~30 GPU-hours/week (verify the
current quota) and this job needs minutes of it. The uploaded data is public
PubMed abstracts — no PHI, no credentialed sources.

The import step validates the row count and a collection **fingerprint** before
installing vectors, and normalises them if the GPU run did not. Silently
indexing misaligned embeddings would corrupt every metric downstream while
looking like a weak model rather than a bad join. The export omits the
concatenated `index_text` to halve the upload, so `notebooks/encode_gpu.py`
rebuilds it — `tests/test_gpu_export.py` pins that reconstruction against
`Collection.index_text` so the two cannot drift apart.

### Reranking headroom (depth-50 ceiling)

A cross-encoder reranking the top 50 can only reorder what the first stage
already found, so its ceiling is the first stage's Recall@50. For BM25 that
bound is worth knowing before spending any GPU time on it:

| | Recall@1 | Recall@10 | Recall@100 |
|---|---|---|---|
| BM25 top-100 | 0.626 | 0.928 | 0.992 |
| + *oracle* rerank of top 50 | **0.984** | 0.984 | 0.992 |

The oracle row is not a result — it is the arithmetic ceiling, measured by
scoring the gold document first wherever it appears in the top 50. It says the
reranker is the highest-value component left: Recall@1 has 36 points of
headroom, while Recall@100 has none. It also validated the rerank plumbing,
since a perfect reranker must reproduce the first stage's Recall@50 exactly
(0.984 both ways) and must not drop Recall@100.

### The PubMedQA title leak

PubMedQA was built by converting article titles that end in a question mark
into questions, so a question and its gold article's title are usually the
*same string*. Over all 1,000 questions the median normalised similarity is
**1.00**, and **78% score ≥ 0.95**.

Indexing titles therefore turns retrieval into string matching:

| Eval index | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|
| Titles indexed | 0.994 | 0.972 | 0.965 |
| **Titles excluded** (headline) | **0.928** | **0.778** | **0.733** |

Both rows are BM25 over the same 39,461 documents. The nDCG and MRR gap is the
real tell: with titles, the gold abstract sits at rank 1 almost every time.
**Titles are excluded from the evaluation index by default** for this reason;
`--include-title` reproduces the leaked numbers. The `app` collection keeps
titles, since real user questions are not copied from article titles.

This also bounds how much credit any retriever here deserves: even without
titles, a PubMedQA question shares vocabulary with its own abstract far more
than a clinician's question would. Treat these as *relative* comparisons
between retrievers, not as an estimate of real-world recall.

## Abstention gate

Full table: [`reports/abstention.md`](reports/abstention.md).

```bash
python3 -m src.eval.run_abstention --run bm25_notitle
python3 -m src.eval.run_abstention --run bm25_notitle --model gbdt --calibration isotonic
```

Each question appears twice: once with its gold abstract in the index
(*answerable*), once with the gold abstract **and its ELink neighbours**
removed (*unanswerable*, where abstaining is correct). Removing the neighbours
matters — they are topically adjacent by construction, and on average **8.6 of
BM25's top 10 are neighbours of the gold article**, so dropping only the gold
abstract would leave most "unanswerable" questions quietly answerable. Folds are
grouped by question so a question's two rows never straddle a split.

| Model | Calibration | AUROC | Brier | ECE | Threshold | Coverage | Risk |
|---|---|---|---|---|---|---|---|
| Logistic | Platt | **0.855** | 0.154 | 0.023 | 0.74 | 0.281 | 0.100 |
| Logistic | none | 0.855 | 0.154 | **0.018** | 0.75 | 0.282 | 0.099 |
| Gradient boosting | isotonic | 0.841 | 0.162 | 0.029 | 0.75 | 0.262 | 0.099 |

Two things worth stating plainly. Logistic regression on these features is
**already calibrated**, and Platt scaling slightly *worsens* ECE (0.018 → 0.023)
— calibration is not free. And at a 10% risk budget the gate answers only **28%
of questions**: honest, and a reminder that the other 72% is what the reranker
and a stronger first stage are for.

### The feature that had to be deleted

The first feature set included `depth_available` (how many candidates
survived). It produced **AUROC 1.0000**. That was a leak, not a result: the
unanswerable condition is *built* by removing documents, so candidate depth is
100 for answerable rows and ~68 for unanswerable ones — the feature encodes the
label. Alone it scored 0.999. At inference time nothing tells you documents were
removed; you just get a ranked list. Dropped, the same model scores **0.855**,
the number reported above. It is still computed as a diagnostic so the removal
stays auditable, and a test asserts it is never trained on.

## Citation verification

`src/generation/citations.py` checks that every sentence *has* a citation and
that the identifier was in the prompt. `src/verify/nli.py` checks the harder
half: does the cited text actually **entail** the sentence? Measured with
`microsoft/deberta-base-mnli` against a held-out abstract:

| Claim | Verdict | Entailment |
|---|---|---|
| Faithful restatement of the conclusion | entailment | 0.988 |
| Plausible but unstated ("reduced all-cause mortality") | neutral | 0.003 |
| Reversed conclusion ("was inferior to") | contradiction | 0.035 |
| Off-topic, same field | neutral | 0.003 |

The common failure is **neutral, not contradiction** — models pad answers with
plausible clinical background the source never states — which is why the
verifier reports three outcomes rather than a binary flag.

An earlier version scored every claim as neutral, including faithful ones
(entailment 0.05). The cause was windowing: premises were built with
`range(0, n - window + 1, stride)`, which never reaches the tail, so for a
four-sentence structured abstract the CONCLUSIONS sentence — where the claim
actually lives — appeared in no window at all. The verifier now scores the whole
source *and* its windows and takes the best match.

## Demo

```bash
python3 -m app.app --collection eval            # gate active (matches its index)
python3 -m app.app --no-verify --no-gate        # fastest: retrieval + answer only
```

Shows the retrieved evidence, the gate's probability, the cited answer, and the
verifier's per-sentence verdict. BM25 is the default retriever, so it starts in
~15 seconds with no GPU.

**The gate is index-specific.** `top1` is an absolute BM25 score, and BM25
scores do not transfer between collections: a gate fitted on the 39,461-document
evaluation index sees `top1 ≈ 21` for answerable questions, while the same
retriever over the application corpus scores 6–10. Pointed at the wrong index it
abstained on *every* question — including one whose top hit was an exact title
match — which reads as a cautious system rather than a broken one. Gates now
carry a `trained_on` tag and the pipeline refuses to apply a mismatched one.

## End-to-end evaluation

```bash
python3 -m src.eval.run_endtoend --limit 50 --resume      # answers + metrics
python3 -m src.eval.make_audit build --n 50               # grading sheet
python3 -m src.eval.make_audit score                      # human vs verifier
python3 -m src.eval.make_plots                            # figures
```

Runs the whole pipeline — retrieve, gate, generate, verify — over both
conditions and records one row per answer
([`reports/endtoend_answers.parquet`](reports/endtoend_answers.parquet),
summary in [`reports/endtoend.md`](reports/endtoend.md)). The run is resumable
because generation is the bottleneck: **~120–250 s per answer on this CPU**, so
a full 1,000-question pass is roughly 40 hours and `--limit` is the normal mode.

The gate runs **before** generation, so a question it rejects costs no LLM call
at all — abstentions complete in 0.0 s. That is both the cheap ordering and the
honest one: generating first and suppressing afterwards just invites the model
to produce something quotable.

Answer accuracy is measured against PubMedQA's yes/no/maybe label via an opt-in
`VERDICT:` line (`require_verdict=True`), which keeps the demo's prose clean
while making accuracy parseable. The verdict line is stripped before citation
checking so it is never counted as an uncited sentence.

### Manual audit

`src/eval/make_audit.py` builds a one-row-per-*sentence* grading sheet with the
cited evidence inline, then scores human labels against the NLI verifier and
reports the agreement rate and confusion matrix. This is the only evidence that
the verifier measures what it claims to — if a careful reader and the verifier
disagree on half the sentences, the reported citation precision is decoration.

## Figures

- [`reports/risk_coverage.png`](reports/risk_coverage.png) — risk vs coverage
  for each gate variant, against the 0.50 base rate and the 10% budget
- [`reports/retrieval_recall.png`](reports/retrieval_recall.png) — Recall@k,
  dashed where titles are indexed (leaked)

## Deploying the demo

[`deploy/space/`](deploy/space/) holds a Hugging Face Space (`app.py`,
`requirements.txt`, Space card). It is **retrieval-only by default**: a free CPU
Space cannot run a 7–8B model at usable speed — the plan lists this as a known
risk — and a demo that times out is worse than one honest about its scope. It
shows retrieval, the abstention gate and the cited sources; setting
`GENERATION_MODEL` and `HF_TOKEN` turns on generated answers through an
inference endpoint.

## Ingestion notes

Things the real data forced, kept here because they are the difference between
a corpus that evaluates honestly and one that looks good by accident.

**Year-stratified PubMed sampling.** The `t2dm` query matches ~100k records and
E-utilities returns them newest-first, so taking the top 30k yields a corpus
from a single recent year. That is a bad distractor pool: PubMedQA's gold
articles span two decades, and a year-skewed index makes retrieval look easy
because the gold abstract is the only one of its vintage. `sampling:
year_stratified` spends one ESearch per year and takes an equal quota from each.

**Bookshelf records are excluded.** NCBI Bookshelf entries (StatPearls, LactMed,
AHRQ reviews) are indexed in PubMed but return as `<PubmedBookArticle>` with no
abstract. Before `NOT pubmedbooks[filter]` was added, some year windows came
back *entirely* as book records, silently consuming the fetch quota and yielding
zero articles.

**Monographs use four heading templates.** Health Canada rewrote the monograph
template around 2016, and the live database still serves all the variants:
numbered upper-case (`1 INDICATIONS`), numbered title-case
(`2. Contraindications`), the pre-2016 named template (`INDICATIONS AND
CLINICAL USE`), and an older one with bare headings (`INDICATIONS`,
`PRECAUTIONS`). A single regex loose enough for all four also matches prose, so
the parser runs each strategy and keeps whichever parse yields the most
recognised sections. Both `canonical_section` (stable key) and `section_title`
(as printed) are stored.

**Table of contents and cross-references.** Every heading appears in the TOC,
and the TOC block is long enough to look like body text; monographs also
cross-reference each other in prose (`see 10 CLINICAL PHARMACOLOGY`). Sections
are therefore found by taking the candidate start that yields the longest
*in-order* run of section numbers, not by a length heuristic.

**Short sections are kept.** A real `CONTRAINDICATIONS` section can be one
sentence. Since TOC stubs are excluded structurally, the length floor is only
40 characters — dropping a short safety section would be the worst failure mode
this corpus has.

**Page furniture is stripped before chunking.** Running headers and `Page 22 of
46` footers land inside whatever section spans a page break, polluting the
embedded chunk and the text the citation verifier checks against. Any short line
repeated across ≥25% of pages is treated as furniture.

## Layout

```
configs/      one YAML per domain/experiment
src/ingest/   eutils.py (NCBI client) parse.py (XML) pubmed.py pubmedqa.py
              neighbors.py (distractor pool) health_canada.py
src/retrieval/ corpus.py (collections) bm25.py dense.py (FAISS + encoders)
              fusion.py (RRF) rerank.py (cross-encoder)
              gpu_export.py (free-GPU bridge)
src/generation/ prompts.py llm.py (Ollama) citations.py answer.py
src/abstention/ dataset.py (answerable/unanswerable) features.py gate.py
src/verify/     nli.py (entailment checking)
src/eval/       retrieval_metrics.py run_retrieval.py run_fusion.py
                run_abstention.py run_endtoend.py make_audit.py
                make_report.py make_plots.py
src/pipeline.py retrieve -> gate -> generate -> verify
app/app.py      Gradio demo
deploy/space/   Hugging Face Space (retrieval-only by default)
notebooks/      encode_gpu.py rerank_gpu.py (run on Kaggle/Colab, not locally)
tests/          154 tests, no network or model downloads required
reports/        ablation tables, risk-coverage curves
```

## Tests

```bash
python3 -m pytest tests/ -q
```

## Data sources and licensing

- **PubMed** abstracts via [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/).
  Abstracts are used for research; full texts are not redistributed, and
  articles are referenced by PMID.
- **Health Canada** [Drug Product Database](https://health-products.canada.ca/api/documentation/dpd-documentation-en.html)
  and product monographs, used under the
  [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).
- **PubMedQA** ([`qiaojin/PubMedQA`](https://huggingface.co/datasets/qiaojin/PubMedQA)), MIT licence.
