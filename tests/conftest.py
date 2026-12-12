"""Tests use the offline `hashing` embedder, so they need no model download.

KAVERI_RAG_TEST_DSN must point at a database the tests may write to.
"""

import os

import pytest

from kaveri_rag import store
from kaveri_rag.evaluate import ROOT
from kaveri_rag.retrieval import ingest

DSN = os.environ.get("KAVERI_RAG_TEST_DSN", "postgresql://postgres:postgres@localhost:5432/kaveri_rag_test")


@pytest.fixture(scope="session")
def conn():
    c = store.connect(DSN)
    c.execute("DROP TABLE IF EXISTS chunks")
    ingest(c, ROOT / "corpus", "hashing")
    yield c
    c.close()
