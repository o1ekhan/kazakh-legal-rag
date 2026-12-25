"""Split long paragraphs into passages that fit the embedding model.

A passage never crosses a paragraph boundary, so every search hit still points at
one article and paragraph.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class Passage:
    id: str
    part: int
    text: str  # the exact wording of the law
    embedded_text: str  # the same with the context the model needs
    chunk: dict

    @property
    def content_hash(self) -> str:
        fields = (self.embedded_text, self.text, *(str(v) for v in self.chunk.values()))
        return hashlib.sha256("\x1f".join(fields).encode("utf-8")).hexdigest()[:32]


def reference(chunk: dict) -> str:
    """Human-readable citation: «Трудовой кодекс РК, ст. 52, п. 1»."""
    article, paragraph = chunk["article_number"], chunk["paragraph_number"]
    if chunk["code_language"] == "kk":
        label = f"{chunk['code_name']}, {article}-бап"
        return f"{label}, {paragraph}-тармақ" if paragraph else label
    label = f"{chunk['code_name']}, ст. {article}"
    return f"{label}, п. {paragraph}" if paragraph else label


def _pieces(line: str, budget: int, count: CountTokens) -> Iterator[str]:
    """Break one line only if it does not fit: by sentence, then by word."""
    if count(line) <= budget:
        yield line
        return
    sentences = re.split(r"(?<=[.;:])\s+", line)
    if len(sentences) > 1:
        for sentence in sentences:
            yield from _pieces(sentence, budget, count)
        return
    words = line.split(" ")
    if len(words) == 1:
        raise ValueError(f"A single word exceeds {budget} tokens: {line[:40]!r}")
    middle = len(words) // 2
    yield from _pieces(" ".join(words[:middle]), budget, count)
    yield from _pieces(" ".join(words[middle:]), budget, count)


def split_chunk(chunk: dict, count: CountTokens, limit: int) -> list[Passage]:
    header = f"{reference(chunk)}. {chunk['article_title']}"
    budget = limit - count(header)
    lines = chunk["text"].split("\n")

    # Later parts of a list are meaningless without the phrase that opens it.
    lead = lines[0] if len(lines) > 1 and lines[0].endswith(":") else ""
    if count(lead) > budget // 4:
        lead = ""

    parts: list[list[str]] = [[]]
    used = 0
    for line in lines:
        for piece in _pieces(line, budget - count(lead), count):
            size = count(piece)
            room = budget - (count(lead) if len(parts) > 1 else 0)
            if parts[-1] and used + size > room:
                parts.append([])
                used = 0
            parts[-1].append(piece)
            used += size

    passages = []
    for number, part in enumerate(parts):
        text = "\n".join(part)
        context = [header, lead, text] if number and lead else [header, text]
        passages.append(
            Passage(f"{chunk['chunk_id']}:{number}", number, text, "\n".join(context), chunk)
        )
    return passages


def split_corpus(chunks: Iterable[dict], count: CountTokens, limit: int) -> list[Passage]:
    return [passage for chunk in chunks for passage in split_chunk(chunk, count, limit)]
