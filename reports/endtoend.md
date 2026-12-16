# End-to-end evaluation

60 answers over 30 questions, model `llama3.2:latest`, BM25 first stage on the evaluation index.

`answerable` rows have the gold abstract in the index; `unanswerable` rows have it and its ELink neighbours removed, so abstaining is the correct behaviour.

| Condition | n | Answered | Abstained | Fully cited | Invented citations | Verdict accuracy |
|---|---|---|---|---|---|---|
| answerable | 30 | 0.47 | 0.53 | 0.64 | 0.00 | 0.64 (n=14) |
| unanswerable | 30 | 0.10 | 0.90 | 0.67 | 0.00 | 0.00 (n=3) |

Mean generation time: 60.9s per answer.
