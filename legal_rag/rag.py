"""The baseline pipeline: one search, one answer."""

from __future__ import annotations

from legal_rag.generation import LLM, Answer, answer_question
from legal_rag.retrieval import Retriever

SOURCES_PER_ANSWER = 6


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, mode: str = "hybrid") -> None:
        self.retriever, self.llm, self.mode = retriever, llm, mode

    def ask(self, question: str, codes: tuple[str, ...] = ()) -> Answer:
        hits = self.retriever.search(question, SOURCES_PER_ANSWER, codes, mode=self.mode)
        return answer_question(self.llm, question, self.retriever.with_context(hits))
