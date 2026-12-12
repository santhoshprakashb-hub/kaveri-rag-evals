# Scorecard

Measured by the `eval` job in GitHub Actions on 12 December 2026,
[run #1](https://github.com/santhoshprakashb-hub/kaveri-rag-evals/actions/runs/48959622250).
Embeddings `BAAI/bge-small-en-v1.5`, reranker `ms-marco-MiniLM-L-6-v2`, pgvector
on PostgreSQL 16. Retrieval scores use the 90 answerable questions in the golden set.

## Retrieval

| Config | hit@1 | hit@3 | hit@5 | MRR@10 | Words in top 5 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.68 | 0.79 | 0.80 | 0.73 | 290 | 11.0 |
| sections | 0.91 | 0.98 | 0.99 | 0.94 | 204 | 9.5 |
| hybrid | 0.84 | 0.94 | 0.97 | 0.90 | 207 | 11.5 |
| hybrid-rerank | 0.96 | 0.99 | 1.00 | 0.97 | 208 | 383.1 |

hit@5 by question kind:

| Config | direct | multi | number | paraphrase |
|---|---:|---:|---:|---:|
| baseline | 0.80 | 1.00 | 0.74 | 0.81 |
| sections | 1.00 | 1.00 | 1.00 | 0.98 |
| hybrid | 1.00 | 1.00 | 0.96 | 0.96 |
| hybrid-rerank | 1.00 | 1.00 | 1.00 | 1.00 |

Missed at 5 — baseline: q007, q018, q024, q026, q035, q042, q044, q046, q048,
q049, q054, q056, q059, q062, q063, q072, q076, q093; sections: q032;
hybrid: q039, q047, q095; hybrid-rerank: none.

## What the numbers say

- **Chunking mattered most.** Cutting by handbook section and putting the
  section title in each chunk took hit@1 from 0.68 to 0.91 and sent the model
  30% fewer words. The naive windows mostly missed questions about figures.
- **Keyword search made things worse here.** Adding BM25 lowered hit@1 from
  0.91 to 0.84: on a small, consistent handbook, common words pull in the wrong
  sections. It is kept only as the candidate pool for the reranker.
- **The reranker gave the best ranking** (hit@1 0.96, every answerable question
  found in the top 5) at a cost: p95 retrieval latency rises from about 10 ms
  to 383 ms on a CPU runner.

## Decision

`hybrid-rerank` is the production configuration: a parent waits for a model
answer anyway, so 0.4 s of retrieval is acceptable for the best first result.
If latency must fall, `sections` is the fallback at 0.91 hit@1.

The gate in [thresholds.yaml](thresholds.yaml) holds `hybrid-rerank` close to
these scores: a change that knocks three or more questions out of first place
fails CI.

## Not measured yet

Answer faithfulness, correctness and refusals need `ANTHROPIC_API_KEY` as a
repository secret, and the judge should be checked against human grading of
20 answers before its scores are trusted.
