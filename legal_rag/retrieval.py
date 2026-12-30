"""Hybrid retrieval: dense + BM25, merged by reciprocal rank, optionally re-ranked."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from legal_rag.glossary import expand
from legal_rag.language import detect_language
from legal_rag.sources import LANGUAGES, SOURCES

MODES = ("dense", "bm25", "hybrid", "rerank")
CANDIDATES = 50
RERANK_CANDIDATES = 20
RRF_K = 60
# With equal weights BM25 drags good dense results down on colloquial questions.
BM25_WEIGHT = 0.25
# How much neighbouring text the best articles may add to the context of the model.
CONTEXT_ARTICLES = 3
CONTEXT_CHARS = 15000
CODE_KEYS = tuple(source.key for source in SOURCES)


class _Embedder(Protocol):
    def embed_query(self, question: str) -> list[float]: ...


class _Store(Protocol):
    def search(self, vector: list[float], limit: int, filter: str) -> list[dict]: ...


class _Lexical(Protocol):
    def search(
        self, question: str, limit: int, codes: Sequence[str], language: str | None
    ) -> list[dict]: ...


class _Reranker(Protocol):
    def scores(self, question: str, texts: Sequence[str]) -> list[float]: ...


def filter_expression(codes: Sequence[str], language: str | None) -> str:
    unknown = set(codes) - set(CODE_KEYS)
    if unknown or (language and language not in LANGUAGES):
        raise ValueError(f"Unknown filter: {sorted(unknown) or language}")
    conditions = []
    if codes:
        quoted = ", ".join(f'"{code}"' for code in codes)
        conditions.append(f"code_key in [{quoted}]")
    if language:
        conditions.append(f'code_language == "{language}"')
    return " and ".join(conditions)


def best_per_chunk(hits: Iterable[dict]) -> list[dict]:
    """Keep the highest-ranked passage of every paragraph."""
    best: dict[str, dict] = {}
    for hit in hits:
        best.setdefault(hit["chunk_id"], hit)
    return list(best.values())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[dict]], weights: Sequence[float] | None = None, k: int = RRF_K
) -> list[dict]:
    scores: dict[str, float] = {}
    hits: dict[str, dict] = {}
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, hit in enumerate(ranking, start=1):
            key = hit["chunk_id"]
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            hits.setdefault(key, hit)
    ordered = sorted(scores, key=lambda key: -scores[key])
    return [{**hits[key], "score": scores[key]} for key in ordered]


def _article(chunk: dict) -> tuple[str, ...]:
    return chunk["code_key"], chunk["code_language"], chunk["article_number"]


class Retriever:
    def __init__(
        self,
        chunks: Sequence[dict],
        embedder: _Embedder,
        store: _Store,
        lexical: _Lexical,
        reranker: _Reranker | None = None,
        bm25_weight: float = BM25_WEIGHT,
    ) -> None:
        self.chunks = {chunk["chunk_id"]: chunk for chunk in chunks}
        self.articles: dict[tuple[str, ...], list[dict]] = {}
        for chunk in chunks:
            self.articles.setdefault(_article(chunk), []).append(chunk)
        self.embedder, self.store, self.lexical = embedder, store, lexical
        self.reranker = reranker
        self.bm25_weight = bm25_weight

    def _dense(self, question: str, codes: Sequence[str], language: str | None) -> list[dict]:
        return best_per_chunk(
            self.store.search(
                self.embedder.embed_query(question),
                limit=CANDIDATES,
                filter=filter_expression(codes, language),
            )
        )

    def search(
        self,
        question: str,
        limit: int = 10,
        codes: Sequence[str] = (),
        language: str | None = "auto",
        mode: str = "hybrid",
        expand_terms: bool = True,
    ) -> list[dict]:
        """Return paragraphs, best first.

        `matched_text` is the passage that was found, `text` the whole paragraph.
        language="auto" searches the version of the law in the language of the question.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if language == "auto":
            language = detect_language(question)
        if expand_terms:
            question = expand(question, language or detect_language(question))
        rankings = []
        if mode != "bm25":
            rankings.append(self._dense(question, codes, language))
        if mode != "dense":
            rankings.append(self.lexical.search(question, CANDIDATES, codes, language))
        if len(rankings) == 1:
            hits = rankings[0]
        else:
            hits = reciprocal_rank_fusion(rankings, (1.0, self.bm25_weight))
        if mode == "rerank":
            hits = self._rerank(question, hits[:RERANK_CANDIDATES])
        return [
            {**self.chunks[h["chunk_id"]], "matched_text": h["text"], "score": h["score"]}
            for h in hits[:limit]
        ]

    def with_context(self, hits: Sequence[dict]) -> list[dict]:
        """Add the other paragraphs of the best articles, in the order of the law.

        A rule and its exceptions or rates are often in neighbouring paragraphs, and
        only one of them resembles the question.
        """
        groups: dict[tuple[str, ...], dict[str, dict]] = {}
        for hit in hits:
            groups.setdefault(_article(hit), {})[hit["chunk_id"]] = hit
        room = CONTEXT_CHARS
        result = []
        for number, (article, found) in enumerate(groups.items()):
            if number >= CONTEXT_ARTICLES:
                result.extend(found.values())
                continue
            for chunk in self.articles[article]:
                if chunk["chunk_id"] in found:
                    result.append(found[chunk["chunk_id"]])
                elif len(chunk["text"]) <= room:
                    room -= len(chunk["text"])
                    result.append({**chunk, "matched_text": chunk["text"]})
        return result

    def rerank(self, question: str, hits: Sequence[dict]) -> list[dict]:
        """Order the results of several searches by relevance to one question."""
        question = expand(question, detect_language(question))
        return self._rerank(question, best_per_chunk(hits), "matched_text")

    def _rerank(self, question: str, hits: Sequence[dict], field: str = "text") -> list[dict]:
        if self.reranker is None:
            raise ValueError("Mode 'rerank' needs a reranker")
        if not hits:
            return []
        texts = [f"{hit['article_title']}\n{hit[field]}" for hit in hits]
        scored = zip(self.reranker.scores(question, texts), hits, strict=True)
        ordered = sorted(scored, key=lambda pair: -pair[0])
        return [{**hit, "score": score} for score, hit in ordered]


def load_retriever(reranker: bool = False) -> Retriever:
    from legal_rag.config import MilvusSettings
    from legal_rag.embeddings import Embedder
    from legal_rag.index import read_corpus
    from legal_rag.lexical import BM25Index
    from legal_rag.store import VectorStore

    chunks = read_corpus()
    model = None
    if reranker:
        from legal_rag.reranker import Reranker

        model = Reranker()
    store = VectorStore(MilvusSettings.from_env())
    return Retriever(chunks, Embedder(), store, BM25Index(chunks), model)
