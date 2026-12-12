"""The retrieval configurations the evaluation compares.

baseline        60-word windows, vector search only
sections        section-aware chunks with titles, vector search only
hybrid          sections + BM25 keyword search, merged by reciprocal rank fusion
hybrid-rerank   hybrid's top 20, re-ordered by a cross-encoder
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import psycopg
from rank_bm25 import BM25Okapi

from kaveri_rag import chunking, store
from kaveri_rag.embedders import get_embedder, get_reranker

WORD = re.compile(r"[a-z0-9]+")
RRF_K = 60


@dataclass(frozen=True)
class Config:
    name: str
    chunker: str          # "fixed" or "sections"
    keyword: bool         # add BM25 and fuse
    rerank: bool          # cross-encoder over the fused top 20


CONFIGS = {
    "baseline": Config("baseline", "fixed", keyword=False, rerank=False),
    "sections": Config("sections", "sections", keyword=False, rerank=False),
    "hybrid": Config("hybrid", "sections", keyword=True, rerank=False),
    "hybrid-rerank": Config("hybrid-rerank", "sections", keyword=True, rerank=True),
}


def chunk_corpus(corpus: dict[str, str], chunker: str) -> list[chunking.Chunk]:
    out = []
    for doc, text in corpus.items():
        out += chunking.fixed_windows(doc, text) if chunker == "fixed" else chunking.sections(doc, text)
    return out


def ingest(conn: psycopg.Connection, corpus_dir: Path, embedder_name: str) -> dict[str, int]:
    """Chunk and embed the corpus once per chunker. Configs that share a chunker share chunks."""
    store.ensure_schema(conn)
    corpus = chunking.load_corpus(corpus_dir)
    embedder = get_embedder(embedder_name)
    return {chunker: store.replace_chunks(conn, chunker, embedder, chunk_corpus(corpus, chunker))
            for chunker in ("fixed", "sections")}


def _tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


class Retriever:
    def __init__(self, conn: psycopg.Connection, config: Config, embedder_name: str) -> None:
        self.conn, self.config, self.embedder_name = conn, config, embedder_name
        self._chunks = store.all_chunks(conn, config.chunker, embedder_name)
        if not self._chunks:
            raise RuntimeError(f"No chunks for {config.chunker}/{embedder_name}: run ingest first")
        self.embedder = get_embedder(embedder_name)  # after the check: loading a model is slow
        self._bm25 = BM25Okapi([_tokens(c["text"]) for c in self._chunks]) if config.keyword else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        pool = 20 if (self.config.keyword or self.config.rerank) else k
        dense = store.vector_search(self.conn, self.config.chunker, self.embedder_name,
                                    self.embedder.embed_query(query), pool)
        ranked = dense
        if self._bm25 is not None:
            scores = self._bm25.get_scores(_tokens(query))
            keyword = sorted(range(len(self._chunks)), key=lambda i: -scores[i])[:pool]
            ranked = self._fuse(dense, [self._chunks[i] for i in keyword])[:pool]
        if self.config.rerank:
            scores = get_reranker(self.embedder_name).scores(query, [c["text"] for c in ranked])
            ranked = [c for _, c in sorted(zip(scores, ranked), key=lambda p: -p[0])]
        return ranked[:k]

    @staticmethod
    def _fuse(*rankings: list[dict]) -> list[dict]:
        scores: dict[int, float] = {}
        by_id: dict[int, dict] = {}
        for ranking in rankings:
            for rank, chunk in enumerate(ranking, 1):
                scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1.0 / (RRF_K + rank)
                by_id[chunk["id"]] = chunk
        return [by_id[i] for i in sorted(scores, key=lambda i: -scores[i])]
