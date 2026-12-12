"""Prompt plumbing and judge parsing, with a fake client: no API calls."""

from types import SimpleNamespace

import pytest

from kaveri_rag import answer


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.reply)])


CHUNKS = [{"text": "Odd-term fees are due on 15 August."}]


def test_answer_sends_numbered_passages_and_the_refusal_rule():
    client = FakeClient("15 August. [1]")
    assert answer.answer("When are fees due?", CHUNKS, client) == "15 August. [1]"
    call = client.calls[0]
    assert "[1] Odd-term fees are due on 15 August." in call["messages"][0]["content"]
    assert answer.REFUSAL in call["system"]


def test_judge_parses_json_even_with_surrounding_text():
    client = FakeClient('Here you go: {"faithful": 1, "correct": 0, "refused": 0, "reason": "wrong date"}')
    g = answer.judge("q", "15 August", "15 July", CHUNKS, client)
    assert (g.faithful, g.correct, g.refused, g.reason) == (1, 0, 0, "wrong date")


@pytest.mark.parametrize("raw", ["no json", '{"faithful": 2, "correct": 1, "refused": 0}'])
def test_judge_rejects_malformed_output(raw):
    with pytest.raises(ValueError):
        answer.parse_judgement(raw)
