import json

import pytest

from legal_rag.agent import LegalAgent, parse_json


def hit(article, code="labour"):
    return {
        "chunk_id": f"{code}:ru:{article}:1",
        "code_key": code,
        "code_name": "Трудовой кодекс РК",
        "code_language": "ru",
        "article_number": article,
        "article_title": "Заголовок",
        "paragraph_number": "1",
        "source_url": f"https://adilet.zan.kz/rus/docs/K1#z{article}",
        "text": f"Норма {article}",
        "matched_text": f"Норма {article}",
        "score": 1.0,
    }


class FakeRetriever:
    def __init__(self, results):
        self.results, self.calls = results, []

    def search(self, question, limit, codes, language, mode):
        self.calls.append((question, tuple(codes), language))
        return self.results.get(question, [])

    def with_context(self, hits):
        return hits


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]

    def complete(self, system, user):
        return self.replies.pop(0)


def test_rewritten_query_and_code_are_used():
    retriever = FakeRetriever({"продолжительность отпуска": [hit("88")]})
    llm = ScriptedLLM(
        {"query": "продолжительность отпуска", "codes": ["labour", "criminal"]},
        {"sufficient": True},
        "24 дня [1].",
    )
    state = LegalAgent(retriever, llm).run("Сколько отдыхать?")
    assert retriever.calls == [
        ("продолжительность отпуска", ("labour",), "ru"),
        ("Сколько отдыхать?", ("labour",), "ru"),
    ]
    assert state["answer"].text == "24 дня (Трудовой кодекс РК, ст. 88, п. 1)."
    assert state["searches"] == 1


def test_rerank_mode_orders_both_searches_by_the_original_question():
    class RerankingRetriever(FakeRetriever):
        def rerank(self, question, hits):
            assert question == "Вопрос?"
            unique = {h["chunk_id"]: h for h in hits}.values()
            return sorted(unique, key=lambda h: h["article_number"] != "56")

    # Article 56 leads one list only; the others are present in both.
    others = [hit(str(n)) for n in range(1, 11)]
    retriever = RerankingRetriever({"запрос": others, "Вопрос?": [hit("56"), *others]})
    llm = ScriptedLLM({"query": "запрос", "codes": []}, {"sufficient": True}, "Ответ [1].")
    state = LegalAgent(retriever, llm, "rerank").run("Вопрос?")
    assert state["hits"][0]["article_number"] == "56"
    assert len(state["hits"]) == 6


def test_weak_context_triggers_one_more_search_that_keeps_earlier_hits():
    retriever = FakeRetriever({"первый": [hit("1")], "второй": [hit("88")]})
    llm = ScriptedLLM(
        {"query": "первый", "codes": ["tax"]},
        {"sufficient": False, "query": "второй", "codes": []},
        "Ответ [1].",
    )
    state = LegalAgent(retriever, llm).run("Вопрос?")
    assert state["searches"] == 2
    assert state["steps"] == ["первый (tax)", "второй (all codes)"]
    assert {h["article_number"] for h in state["hits"]} == {"1", "88"}
    assert llm.replies == []


def test_stops_after_the_last_search_and_refuses_without_sources():
    retriever = FakeRetriever({})
    llm = ScriptedLLM({"query": "нет такого", "codes": []})
    state = LegalAgent(retriever, llm).run("Вопрос?")
    assert state["searches"] == 2
    assert state["answer"].refused


def test_broken_model_output_falls_back_to_the_question():
    retriever = FakeRetriever({"Вопрос?": [hit("5")]})
    llm = ScriptedLLM("не JSON", "тоже не JSON", "Ответ [1].")
    state = LegalAgent(retriever, llm).run("Вопрос?")
    assert retriever.calls == [("Вопрос?", (), "ru")]
    assert not state["answer"].refused


@pytest.mark.parametrize(
    ("raw", "value"),
    [('```json\n{"a": 1}\n```', {"a": 1}), ("нет", {}), ("{плохо}", {}), ("[1]", {})],
)
def test_parse_json(raw, value):
    assert parse_json(raw) == value
