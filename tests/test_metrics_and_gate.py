import pytest

from kaveri_rag.evaluate import first_hit_rank, gate, retrieval_metrics


def test_hit_rank_ignores_case_and_whitespace():
    chunks = [{"text": "nothing here"}, {"text": "Odd-term   fees are\ndue on 15 August."}]
    assert first_hit_rank(chunks, ["odd-term fees are due on 15 August"]) == 2
    assert first_hit_rank(chunks, ["not present"]) is None


def test_retrieval_metrics():
    m = retrieval_metrics([1, 2, None, 6])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@5"] == 0.5
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 1 / 6) / 4)


def test_gate_fails_when_a_change_drops_below_the_agreed_minimum():
    report = {"configs": {"hybrid-rerank": {"hit@5": 0.71, "answers": {"faithfulness": 0.99}}}}
    assert gate(report, {"hybrid-rerank": {"hit@5": 0.70, "faithfulness": 0.95}}) == []
    failures = gate(report, {"hybrid-rerank": {"hit@5": 0.80}})
    assert failures == ["hybrid-rerank hit@5 = 0.710, below the agreed 0.8"]


def test_gate_skips_answer_metrics_when_answers_were_not_run():
    report = {"configs": {"hybrid": {"hit@5": 0.9}}}
    assert gate(report, {"hybrid": {"hit@5": 0.8, "faithfulness": 0.95}}) == []


def test_gate_reports_a_missing_config():
    assert gate({"configs": {}}, {"hybrid": {"hit@5": 0.5}}) == ["hybrid: not evaluated"]
