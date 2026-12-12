# Discovery notes: Kaveri College Group

Kaveri College Group is a fictional customer, and the handbook in `corpus/` is
written for this project: its rules, fees and dates are invented, so every
answer in the golden set is known exactly.

## What the customer said

The admissions office reported that the policy assistant gave two wrong answers
about fee refunds. Before the assistant goes to parents for the admissions
season, they want evidence it can be trusted, and a way to know when a later
change makes it worse.

## What "good" means, agreed in discovery

| Question from the customer | How it is measured |
|---|---|
| Does it find the right rule? | hit@k and MRR against the evidence passages in the golden set |
| Does it make things up? | Faithfulness: every claim in the answer is supported by the retrieved passages (LLM judge) |
| Is the answer right? | Correctness against the reference answer (LLM judge) |
| Does it admit when the handbook is silent? | Refusal rate on the 10 unanswerable questions |
| Will a later change quietly break it? | A CI gate that fails below the agreed thresholds |

## The golden set

100 questions in `evals/golden.yaml`, written the way parents and students ask:
54 paraphrased, 27 asking for a figure, 5 close to the handbook's own wording,
4 that need two passages, and 10 the handbook cannot answer. Every evidence
passage is checked word for word against the handbook by the test suite, so
the scores cannot drift away from the documents.

## Decisions

- **Retrieval is scored without a model call.** Hit rates need only the golden
  passages, so they run on every push for free and cannot be fooled by a fluent
  answer.
- **Answers are scored by a judge with a written rubric**, and only when an API
  key is configured. A judge should be checked against human grading before its
  scores are trusted; that check has not been done yet.
- **pgvector instead of a separate vector database.** The handbook is small and
  the customer already runs PostgreSQL.

## Known limits

- The handbook is about 3,100 words, much smaller than a real one. Rankings
  between configurations matter more here than the absolute scores.
- The judge's agreement with human grading has not been measured.
