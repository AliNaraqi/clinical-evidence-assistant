# Abstention gate

A calibrated classifier over retrieval-score features decides whether to answer at all. The benchmark is the plan's answerable / unanswerable split: each question appears twice, once with its gold abstract in the index and once with the gold abstract **and its ELink neighbours** removed, where the correct behaviour is to abstain.

Splits are grouped by question, so the answerable and unanswerable rows for the same question never land on opposite sides of a fold.

| Run | Model | Calibration | AUROC | AUPRC | Brier | ECE | Threshold | Coverage | Risk |
|---|---|---|---|---|---|---|---|---|---|
| bm25_notitle | logistic | sigmoid | **0.855** | 0.864 | 0.154 | 0.022 | 0.74 | 0.281 | 0.100 |
| bm25_notitle | gbdt | isotonic | **0.841** | 0.845 | 0.162 | 0.029 | 0.75 | 0.262 | 0.099 |
| bm25_notitle | logistic | none | **0.855** | 0.863 | 0.154 | 0.018 | 0.75 | 0.282 | 0.099 |

`Coverage` is the share of questions answered at the selected threshold; `risk` is the share of those answers that should have been abstentions. The threshold is chosen as the highest coverage keeping risk within the budget, not fixed at 0.5.

## Risk-coverage

### bm25_notitle / logistic / sigmoid

| Coverage | Risk | Threshold |
|---|---|---|
| 1.00 | 0.500 | 0.032 |
| 0.90 | 0.458 | 0.131 |
| 0.80 | 0.401 | 0.182 |
| 0.70 | 0.344 | 0.250 |
| 0.60 | 0.282 | 0.336 |
| 0.50 | 0.223 | 0.451 |

### bm25_notitle / gbdt / isotonic

| Coverage | Risk | Threshold |
|---|---|---|
| 1.00 | 0.500 | 0.020 |
| 0.90 | 0.455 | 0.126 |
| 0.80 | 0.406 | 0.188 |
| 0.70 | 0.348 | 0.262 |
| 0.60 | 0.298 | 0.347 |
| 0.50 | 0.239 | 0.459 |

### bm25_notitle / logistic / none

| Coverage | Risk | Threshold |
|---|---|---|
| 1.00 | 0.500 | 0.026 |
| 0.90 | 0.457 | 0.125 |
| 0.80 | 0.402 | 0.176 |
| 0.70 | 0.345 | 0.246 |
| 0.60 | 0.282 | 0.333 |
| 0.50 | 0.224 | 0.450 |
