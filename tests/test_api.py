from fastapi.testclient import TestClient

from kaveri_rag import api, store
from kaveri_rag.retrieval import CONFIGS, Retriever

from .conftest import DSN


def test_ask_without_a_model_returns_sources(conn, monkeypatch):
    monkeypatch.setattr(api, "retriever", lambda: Retriever(store.connect(DSN), CONFIGS["hybrid"], "hashing"))
    client = TestClient(api.app)
    r = client.post("/ask", json={"question": "When are odd-term fees due?", "answer": False})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] is None and len(body["sources"]) == 5
    assert body["sources"][0]["doc"].endswith(".md")


def test_question_length_is_validated():
    assert TestClient(api.app).post("/ask", json={"question": "x"}).status_code == 422
