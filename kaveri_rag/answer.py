"""Grounded answers and the LLM judge. Both call Claude and need ANTHROPIC_API_KEY.

The answer prompt allows only the retrieved passages as evidence and asks for a
fixed refusal when they do not contain the answer. The judge scores each answer
against the passages and the golden answer with a written rubric.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

REFUSAL = "The handbook does not cover this. Please contact the college office."
ANSWER_MODEL = os.environ.get("KAVERI_ANSWER_MODEL", "claude-haiku-5-5")
JUDGE_MODEL = os.environ.get("KAVERI_JUDGE_MODEL", "claude-sonnet-5-5")

ANSWER_SYSTEM = f"""You answer questions from students and parents of Kaveri College Group.
Use only the handbook passages provided. Quote figures, dates and conditions exactly as written.
If the passages do not contain the answer, reply with exactly: {REFUSAL}
Keep the answer to three sentences or fewer. End with the passage numbers you used, like [1][3]."""

JUDGE_SYSTEM = """You grade a helpdesk answer. Reply with JSON only:
{"faithful": 0 or 1, "correct": 0 or 1, "refused": 0 or 1, "reason": "<one sentence>"}

faithful = 1 if every factual claim in the answer is supported by the passages; 0 if any claim is not.
correct  = 1 if the answer agrees with the reference answer on every figure, date and condition the
           question asks about; extra supported detail is fine. For a reference answer of
           "The handbook does not say", correct = 1 only if the answer declines to answer.
refused  = 1 if the answer says the handbook does not cover the question."""


@dataclass
class Graded:
    answer: str
    faithful: int
    correct: int
    refused: int
    reason: str


def _client():
    import anthropic
    return anthropic.Anthropic()


def _text(response) -> str:
    return "".join(block.text for block in response.content if getattr(block, "type", "") == "text").strip()


def format_passages(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))


def answer(question: str, chunks: list[dict], client=None) -> str:
    client = client or _client()
    response = client.messages.create(
        model=ANSWER_MODEL, max_tokens=400, system=ANSWER_SYSTEM,
        messages=[{"role": "user", "content": f"Passages:\n{format_passages(chunks)}\n\nQuestion: {question}"}],
    )
    return _text(response)


def parse_judgement(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError(f"Judge returned no JSON: {raw[:200]!r}")
    data = json.loads(match.group(0))
    for key in ("faithful", "correct", "refused"):
        if data.get(key) not in (0, 1):
            raise ValueError(f"Judge field {key!r} must be 0 or 1: {data!r}")
    return data


def judge(question: str, reference: str, response_text: str, chunks: list[dict], client=None) -> Graded:
    client = client or _client()
    prompt = (f"Passages:\n{format_passages(chunks)}\n\nQuestion: {question}\n\n"
              f"Reference answer: {reference}\n\nAnswer to grade: {response_text}")
    raw = _text(client.messages.create(model=JUDGE_MODEL, max_tokens=300, system=JUDGE_SYSTEM,
                                       messages=[{"role": "user", "content": prompt}]))
    data = parse_judgement(raw)
    return Graded(response_text, data["faithful"], data["correct"], data["refused"], data.get("reason", ""))
