"""The golden set itself must be trustworthy before any score built on it is."""

from collections import Counter

import yaml

from kaveri_rag.chunking import load_corpus
from kaveri_rag.evaluate import ROOT, normalise

GOLDEN = yaml.safe_load((ROOT / "evals" / "golden.yaml").read_text())
CORPUS = normalise(" ".join(load_corpus(ROOT / "corpus").values()))


def test_one_hundred_unique_questions():
    ids = [q["id"] for q in GOLDEN]
    assert len(ids) == 100 and len(set(ids)) == 100


def test_kinds_are_known_and_ten_are_unanswerable():
    kinds = Counter(q["kind"] for q in GOLDEN)
    assert set(kinds) <= {"direct", "paraphrase", "number", "multi", "unanswerable"}
    assert kinds["unanswerable"] == 10


def test_every_evidence_passage_is_in_the_handbook_word_for_word():
    missing = [(q["id"], e) for q in GOLDEN for e in q["evidence"] if normalise(e) not in CORPUS]
    assert missing == []


def test_answerable_questions_have_evidence_and_unanswerable_have_none():
    for q in GOLDEN:
        assert bool(q["evidence"]) == (q["kind"] != "unanswerable"), q["id"]
        assert q["answer"].strip(), q["id"]


def test_multi_questions_need_two_passages():
    assert all(len(q["evidence"]) >= 2 for q in GOLDEN if q["kind"] == "multi")
