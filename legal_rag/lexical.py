"""BM25 over the corpus, held in memory."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

# Russian and Kazakh are inflected at the end of the word, and there is no common
# Kazakh stemmer. Keeping the beginning of the word works for both languages.
STEM_LENGTH = 6
# Words of a question, not of its topic. They are rare in statutes, so without this
# list BM25 gives them a high weight and finds articles that merely contain "можно".
STOP_WORDS = frozenset(
    """
    а без будет бы в во где для до его ее если есть же за и из или их к как какая какие какой
    каком какую когда кто куда ли мне может можно мой моя мы на надо не нужно нужен о об он она
    они от по под при с сам со сколько так такое то том у чего чем через что чтобы это я
    ала алады ба бар бе бола болады деген деп да де егер екен және қай қайда қалай қандай қанша
    қашан керек кім ма маған маған ме мен мені менің немесе неше не ол оны осы па пе
    үшін
    """.split()
)


def tokenize(text: str, stem_length: int | None = STEM_LENGTH) -> list[str]:
    tokens = re.findall(r"\w+", text.lower().replace("ё", "е"))
    return [token[:stem_length] for token in tokens if token not in STOP_WORDS]


class BM25Index:
    def __init__(self, chunks: Sequence[dict], stem_length: int | None = STEM_LENGTH) -> None:
        self.chunks = list(chunks)
        self.stem_length = stem_length
        self.codes = np.array([chunk["code_key"] for chunk in self.chunks])
        self.languages = np.array([chunk["code_language"] for chunk in self.chunks])
        self.model = BM25Okapi(
            [tokenize(f"{c['article_title']}\n{c['text']}", stem_length) for c in self.chunks]
        )

    def search(
        self, question: str, limit: int, codes: Sequence[str] = (), language: str | None = None
    ) -> list[dict]:
        scores = self.model.get_scores(tokenize(question, self.stem_length))
        allowed = scores > 0
        if codes:
            allowed &= np.isin(self.codes, list(codes))
        if language:
            allowed &= self.languages == language
        candidates = np.flatnonzero(allowed)
        ranked = candidates[np.argsort(-scores[candidates], kind="stable")][:limit]
        return [{**self.chunks[i], "score": float(scores[i])} for i in ranked]
