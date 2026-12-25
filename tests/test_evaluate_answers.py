from legal_rag.evaluate_answers import CountingLLM, predict, score, summarize
from legal_rag.generation import Answer, Citation

QUESTION = {
    "id": "q1-ru",
    "question": "?",
    "code_key": "labour",
    "articles": ["88"],
}
UNANSWERABLE = {**QUESTION, "code_key": None, "articles": []}


def test_score_citations():
    scores = score(QUESTION, [("labour", "88"), ("labour", "88"), ("labour", "92")], False)
    assert scores == {"false_refusal": 0, "citation_recall": 1, "citation_precision": 0.5}
    assert score(QUESTION, [("tax", "88")], False)["citation_recall"] == 0


def test_score_refusals():
    refused = score(QUESTION, [], True)
    assert refused == {"false_refusal": 1, "citation_recall": 0, "citation_precision": None}
    assert score(UNANSWERABLE, [], True) == {"correct_refusal": 1}
    assert score(UNANSWERABLE, [("tax", "1")], False) == {"correct_refusal": 0}


def test_summary_ignores_undefined_values():
    base = {"llm_calls": 1, "seconds": 2.0}
    rows = [
        {**base, "scores": score(QUESTION, [("labour", "88")], False)},
        {**base, "scores": score(QUESTION, [], True)},
        {**base, "scores": score(UNANSWERABLE, [], True)},
    ]
    assert summarize(rows) == {
        "citation_precision": 1,
        "citation_recall": 0.5,
        "false_refusal": 0.5,
        "correct_refusal": 1,
        "llm_calls": 1,
        "seconds": 2,
    }


def test_predict_records_cited_articles_and_calls():
    class Model:
        def complete(self, system, user):
            return "x"

    llm = CountingLLM(Model())

    def ask(question):
        llm.complete("", question)
        citation = Citation("Трудовой кодекс РК, ст. 88", "url", "labour:ru:88:0")
        return Answer("24 дня", (citation,), False, "ru")

    row = predict(QUESTION, ask, llm)
    assert row["cited"] == [("labour", "88")]
    assert row["llm_calls"] == 1
