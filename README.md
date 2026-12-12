# kaveri-rag-evals

A helpdesk assistant that answers student and parent questions from a college
handbook, with a 100-question golden set that measures whether it finds the
right rule, and a CI gate that fails any change that makes it worse.

Part of a forward deployed engineering portfolio built around one fictional
customer, **Kaveri College Group**. The handbook is invented for this project.

## The customer problem

Kaveri's admissions office says the policy assistant answered two fee-refund
questions wrongly. Before it goes to parents, they want proof it can be
trusted, and a way to catch a later change that quietly breaks it. What
"trusted" means was agreed in discovery: see [docs/discovery.md](docs/discovery.md).

## What it does

- **Retrieval-augmented answers** over the handbook in [corpus/](corpus/),
  stored in PostgreSQL with pgvector, served by a FastAPI `/ask` endpoint.
- **Four retrieval configurations**, scored side by side on the same questions:

| Config | Chunks | Search |
|---|---|---|
| `baseline` | 60-word windows, ignoring headings | vector only |
| `sections` | one per handbook section, titled with document and section | vector only |
| `hybrid` | sections | vector + BM25 keyword, merged by reciprocal rank fusion |
| `hybrid-rerank` | sections | hybrid top 20, re-ordered by a cross-encoder |

- **A golden set** of 100 questions in [evals/golden.yaml](evals/golden.yaml):
  54 paraphrased, 27 asking for a figure, 5 in the handbook's own words, 4 that
  need two passages and 10 the handbook cannot answer. Every answerable question
  names the passages that hold its answer, and a test checks each one word for
  word against the handbook.
- **Retrieval metrics** (hit@1, hit@3, hit@5, MRR@10, words sent to the model,
  latency) on every push, with no model calls.
- **Answer metrics** when an Anthropic API key is set: Claude answers from the
  top 5 passages or refuses, and a judge model scores faithfulness, correctness
  and refusals against a written rubric ([kaveri_rag/answer.py](kaveri_rag/answer.py)).
- **A quality gate**: the `eval` CI job fails when a configuration drops below
  the minimums in `evals/thresholds.yaml`.

Models: `BAAI/bge-small-en-v1.5` embeddings and the `ms-marco-MiniLM-L-6-v2`
cross-encoder, both run on CPU through fastembed.

## Results

Scores come from the `eval` job in GitHub Actions, which runs the real models
against pgvector. The latest scorecard, and the thresholds agreed from it, are
in [evals/SCORECARD.md](evals/SCORECARD.md). Each run's full report is attached
to the run as the `eval-results` artifact.

The answer metrics are not run yet: they need `ANTHROPIC_API_KEY` set as a
repository secret, and the judge needs checking against human grading first.

## Run it

Requirements: Python 3.11+ and Docker (or PostgreSQL 16 with pgvector).

```bash
docker compose up -d
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Score every configuration (downloads the models on first run)
python -m kaveri_rag.evaluate --embedder bge-small

# Also generate and judge answers
export ANTHROPIC_API_KEY=...
python -m kaveri_rag.evaluate --embedder bge-small --answers

# Serve the assistant
uvicorn kaveri_rag.api:app --port 8000
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How much is refunded if I withdraw 10 days after classes start?"}'
```

## Test it

The unit tests use an offline stand-in embedder, so they need no model download:

```bash
createdb kaveri_rag_test
KAVERI_RAG_TEST_DSN=postgresql://postgres:postgres@localhost:5432/kaveri_rag_test pytest -v
```

They check the golden set itself, chunking, the metrics, the gate (including a
change that drops below the minimum), every retrieval configuration, the
answer and judge plumbing with a fake client, and the API.

## Layout

```
corpus/                  the Kaveri student handbook, 10 documents
evals/golden.yaml        100 questions, reference answers and evidence passages
kaveri_rag/chunking.py   fixed windows and section-aware chunks
kaveri_rag/retrieval.py  the four configurations
kaveri_rag/store.py      pgvector storage and search
kaveri_rag/answer.py     grounded answers and the LLM judge
kaveri_rag/evaluate.py   scoring, scorecard and gate
kaveri_rag/api.py        the /ask endpoint
docs/discovery.md        what the customer needed and the decisions made
```

## Known limits

- The handbook is about 3,100 words, so absolute scores run higher than they
  would on a real one; the ranking between configurations is the useful part.
- The judge has not yet been compared with human grading.

## Licence

MIT
