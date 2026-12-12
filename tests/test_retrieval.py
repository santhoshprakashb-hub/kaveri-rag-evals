import pytest

from kaveri_rag.retrieval import CONFIGS, Retriever


@pytest.mark.parametrize("name", list(CONFIGS))
def test_every_config_returns_k_distinct_chunks(conn, name):
    results = Retriever(conn, CONFIGS[name], "hashing").search("hostel fee refund", k=5)
    assert len(results) == 5 and len({r["id"] for r in results}) == 5


def test_hybrid_finds_an_exact_figure(conn):
    top = Retriever(conn, CONFIGS["hybrid"], "hashing").search("Rs 7,600 per month hostel refund", k=3)
    assert any("Rs 7,600 per month" in r["text"] for r in top)


def test_fusion_merges_and_deduplicates():
    a = [{"id": 1}, {"id": 2}, {"id": 3}]
    b = [{"id": 3}, {"id": 4}]
    fused = Retriever._fuse(a, b)
    assert [c["id"] for c in fused][0] == 3  # in both rankings
    assert sorted(c["id"] for c in fused) == [1, 2, 3, 4]


def test_missing_ingest_is_a_clear_error(conn):
    with pytest.raises(RuntimeError, match="run ingest first"):
        Retriever(conn, CONFIGS["sections"], "bge-small")
