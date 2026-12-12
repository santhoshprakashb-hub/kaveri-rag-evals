from kaveri_rag.chunking import fixed_windows, load_corpus, sections
from kaveri_rag.evaluate import ROOT

CORPUS = load_corpus(ROOT / "corpus")


def test_sections_carry_document_and_section_titles():
    chunks = sections("03-refunds.md", CORPUS["03-refunds.md"])
    assert chunks[0].text.startswith("Refunds and withdrawal > ")
    assert any(c.title == "Refunds and withdrawal > Hostel refund" for c in chunks)


def test_long_sections_are_split_but_nothing_is_lost():
    for doc, text in CORPUS.items():
        chunks = sections(doc, text, max_words=40)
        body_words = sum(len(c.text.split("\n", 1)[1].split()) for c in chunks)
        source_words = sum(len(l.split()) for l in text.splitlines() if not l.startswith("#"))
        assert body_words == source_words, doc


def test_fixed_windows_cover_every_word_once():
    text = CORPUS["02-fees-and-payments.md"]
    chunks = fixed_windows("02-fees-and-payments.md", text, size=60)
    assert " ".join(c.text for c in chunks).split() == text.split()
    assert all(len(c.text.split()) <= 60 for c in chunks)
