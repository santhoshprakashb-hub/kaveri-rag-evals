"""The helpdesk API: one endpoint that retrieves passages and answers from them.

    uvicorn kaveri_rag.api:app --port 8000
    curl -s localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "When are odd-term fees due?"}'
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from kaveri_rag import store
from kaveri_rag.retrieval import CONFIGS, Retriever

DSN = os.environ.get("KAVERI_RAG_DSN", "postgresql://postgres:postgres@localhost:5432/kaveri_rag")
EMBEDDER = os.environ.get("KAVERI_EMBEDDER", "bge-small")
CONFIG = os.environ.get("KAVERI_RETRIEVAL", "hybrid-rerank")

app = FastAPI(title="Kaveri handbook assistant")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    answer: bool = Field(True, description="False returns passages only, with no model call")


@lru_cache(maxsize=1)
def retriever() -> Retriever:
    return Retriever(store.connect(DSN), CONFIGS[CONFIG], EMBEDDER)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "config": CONFIG, "embedder": EMBEDDER}


@app.post("/ask")
def ask(q: Question) -> dict:
    passages = retriever().search(q.question, k=5)
    sources = [{"n": i, "doc": p["doc"], "title": p["title"]} for i, p in enumerate(passages, 1)]
    if not q.answer:
        return {"answer": None, "sources": sources, "passages": [p["text"] for p in passages]}
    from kaveri_rag.answer import answer
    return {"answer": answer(q.question, passages), "sources": sources}
