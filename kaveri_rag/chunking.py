"""Two ways to cut the handbook into chunks, so the evaluation can compare them.

fixed_windows   every 60 words, ignoring headings (the naive first attempt)
sections        one chunk per handbook section, split further only when long,
                with the document and section title written into the chunk
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc: str          # file name, e.g. 03-refunds.md
    title: str        # "Refunds and withdrawal > Tuition refund"
    text: str         # the text that is embedded and shown to the model
    ordinal: int      # position within the document


def load_corpus(folder: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}


def fixed_windows(doc: str, markdown: str, size: int = 60, overlap: int = 0) -> list[Chunk]:
    words = markdown.split()
    step = max(1, size - overlap)
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start:start + size])
        if piece:
            chunks.append(Chunk(doc, f"{doc} words {start}-{start + size}", piece, i))
        if start + size >= len(words):
            break
    return chunks


def sections(doc: str, markdown: str, max_words: int = 160) -> list[Chunk]:
    lines = markdown.splitlines()
    doc_title = next((l[2:].strip() for l in lines if l.startswith("# ")), doc)
    blocks: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in lines:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            blocks.append((line[3:].strip(), []))
        else:
            blocks[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, body_lines in blocks:
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        title = f"{doc_title} > {heading}"
        for part in _split_long(body, max_words):
            chunks.append(Chunk(doc, title, f"{title}\n{part}", len(chunks)))
    return chunks


def _split_long(body: str, max_words: int) -> list[str]:
    """Keep a section whole if it fits; otherwise split on sentence ends."""
    if len(body.split()) <= max_words:
        return [body]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z|-])", body)
    parts, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            parts.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        parts.append(" ".join(current))
    return parts
