# Retrieval ablation

PubMedQA `pqa_labeled`, 1000 questions, 39,461-document evaluation index (1,000 gold abstracts + ELink neighbour distractors).

Each question has exactly one gold document, so Recall@k is a hit rate and nDCG@k reduces to `1/log2(rank+1)`. nDCG and MRR are the columns that separate configurations which tie on Recall@10.

## Titles excluded (headline results)

| Retriever | Recall@1 | Recall@10 (95% CI) | Recall@100 | nDCG@10 | MRR | Median rank | Index (s) | Search (ms/query) |
|---|---|---|---|---|---|---|---|---|
| BM25 (sparse) | 0.626 | **0.928** (0.912–0.944) | 0.992 | 0.778 | 0.733 | 1 | 25 | 1.1 |

## Titles indexed (leaked — reference only)

PubMedQA questions are derived from article titles (median normalised similarity 1.00; 78% score >= 0.95), so indexing titles lets a lexical retriever match the gold abstract on the question string itself. These rows measure that leak, not retrieval quality.

| Retriever | Recall@1 | Recall@10 (95% CI) | Recall@100 | nDCG@10 | MRR | Median rank | Index (s) | Search (ms/query) |
|---|---|---|---|---|---|---|---|---|
| BM25 (sparse) | 0.946 | **0.994** (0.989–0.998) | 0.999 | 0.972 | 0.965 | 1 | 24 | 1.1 |
