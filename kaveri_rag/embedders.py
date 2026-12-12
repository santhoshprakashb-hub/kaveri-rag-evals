"""Embedding and reranking models.

`bge-small` is the real model (BAAI/bge-small-en-v1.5 through fastembed, 384
dimensions, runs on CPU). The model is downloaded on first use.

`hashing` is a deterministic stand-in with no download, used by the unit tests
and for offline development. It only knows word overlap, so its retrieval
scores are not meaningful: the published scorecard always uses `bge-small`.
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

DIMENSIONS = 384
TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashingEmbedder:
    name = "hashing"

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * DIMENSIONS
        for token in TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            v[h % DIMENSIONS] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FastEmbedEmbedder:
    name = "bge-small"
    MODEL = "BAAI/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self) -> None:
        from fastembed import TextEmbedding
        self._model = TextEmbedding(self.MODEL)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self.QUERY_PREFIX + text]))).tolist()


class CrossEncoderReranker:
    MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(self) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self._model = TextCrossEncoder(self.MODEL)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


class OverlapReranker:
    """Offline stand-in for tests: scores by shared words."""

    def scores(self, query: str, texts: list[str]) -> list[float]:
        q = set(TOKEN.findall(query.lower()))
        return [len(q & set(TOKEN.findall(t.lower()))) / (len(q) or 1) for t in texts]


@lru_cache(maxsize=None)
def get_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "bge-small":
        return FastEmbedEmbedder()
    raise ValueError(f"Unknown embedder {name!r}: use bge-small or hashing")


@lru_cache(maxsize=None)
def get_reranker(embedder_name: str):
    return OverlapReranker() if embedder_name == "hashing" else CrossEncoderReranker()
