import pytest

from legal_rag.glossary import expand
from legal_rag.language import detect_language
from legal_rag.lexical import BM25Index, tokenize
from legal_rag.retrieval import (
    Retriever,
    best_per_chunk,
    filter_expression,
    reciprocal_rank_fusion,
)


def chunk(chunk_id, text, title="Заголовок"):
    code, language, article, paragraph = chunk_id.split(":")
    return {
        "chunk_id": chunk_id,
        "code_key": code,
        "code_language": language,
        "article_number": article,
        "article_title": title,
        "paragraph_number": paragraph,
        "text": text,
    }


CHUNKS = [
    chunk("labour:ru:1:1", "Работодатель обязан предоставить ежегодный оплачиваемый отпуск"),
    chunk("labour:ru:2:1", "Трудовой договор заключается в письменной форме"),
    chunk("tax:ru:3:1", "Налоговый период составляет календарный год"),
    chunk("tax:ru:4:1", "Налогоплательщик представляет ее ежегодно", "Декларация"),
    chunk("labour:kk:1:1", "Жұмыс беруші жыл сайынғы ақылы еңбек демалысын беруге міндетті"),
    chunk("tax:kk:3:1", "Салықтық кезең күнтізбелік жыл болып табылады"),
]


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("Сколько дней длится отпуск?", "ru"),
        ("Не выплатили зарплату, что говорит кодекс?", "ru"),
        ("Еңбек демалысы қанша күн?", "kk"),
        ("Салык канша болады", "kk"),
    ],
)
def test_detect_language(question, language):
    assert detect_language(question) == language


def test_stemming_matches_inflected_forms():
    assert tokenize("отпуска") == tokenize("отпуском")
    assert tokenize("Жұмыскерге") == tokenize("жұмыскердің")
    assert tokenize("отпуска", None) != tokenize("отпуском", None)
    assert tokenize("Можно ли мне взять отпуск?") == ["взять", "отпуск"]


def test_bm25_respects_filters():
    index = BM25Index(CHUNKS)
    assert index.search("отпуском", 5)[0]["chunk_id"] == "labour:ru:1:1"
    assert index.search("отпуском", 5, codes=["tax"]) == []
    assert {h["code_language"] for h in index.search("жыл", 5, language="kk")} == {"kk"}
    assert index.search("квантовая", 5) == []


def test_filter_expression():
    assert filter_expression([], None) == ""
    assert filter_expression(["tax", "labour"], "ru") == (
        'code_key in ["tax", "labour"] and code_language == "ru"'
    )
    with pytest.raises(ValueError):
        filter_expression(['tax"] or 1 == 1'], None)
    with pytest.raises(ValueError):
        filter_expression([], "en")


def test_best_per_chunk_keeps_first_part():
    hits = [{"chunk_id": "a", "part": 2}, {"chunk_id": "b", "part": 0}, {"chunk_id": "a", "part": 1}]
    assert best_per_chunk(hits) == hits[:2]


def test_rrf_rewards_agreement():
    a, b, c = ({"chunk_id": x} for x in "abc")
    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    assert [h["chunk_id"] for h in fused] == ["b", "a", "c"]
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_weights():
    a, b = {"chunk_id": "a"}, {"chunk_id": "b"}
    assert reciprocal_rank_fusion([[a], [b]], (0.25, 1.0))[0]["chunk_id"] == "b"


class FakeEmbedder:
    def embed_query(self, question):
        return [0.0]


class FakeStore:
    def __init__(self, ids):
        self.ids, self.filters = ids, []

    def search(self, vector, limit, filter):
        self.filters.append(filter)
        by_id = {c["chunk_id"]: c for c in CHUNKS}
        return [{**by_id[i], "text": "part", "score": 0.9} for i in self.ids]


class FakeReranker:
    def scores(self, question, texts):
        return [float("Декларация" in text) for text in texts]


def make(ids=("labour:ru:2:1", "labour:ru:1:1")):
    store = FakeStore(ids)
    return Retriever(CHUNKS, FakeEmbedder(), store, BM25Index(CHUNKS), FakeReranker()), store


def test_hybrid_merges_and_returns_full_paragraph():
    retriever, store = make()
    top = retriever.search("ежегодный отпуск")[0]
    assert top["chunk_id"] == "labour:ru:1:1"
    assert top["text"] == CHUNKS[0]["text"]
    assert store.filters == ['code_language == "ru"']


def test_dense_mode_keeps_passage_and_order():
    retriever, _ = make()
    hits = retriever.search("отпуск", mode="dense", language=None)
    assert [h["chunk_id"] for h in hits] == ["labour:ru:2:1", "labour:ru:1:1"]
    assert hits[0]["matched_text"] == "part"


def test_rerank_mode_reorders():
    retriever, _ = make(("tax:ru:3:1", "tax:ru:4:1"))
    dense = retriever.search("период", mode="dense", codes=["tax"])
    reranked = retriever.search("период", mode="rerank", codes=["tax"])
    assert dense[0]["article_number"] == "3"
    assert reranked[0]["article_number"] == "4"
    assert reranked[0]["score"] == 1.0


def test_rerank_merges_results_of_several_searches():
    retriever, _ = make(("tax:ru:3:1", "tax:ru:4:1"))
    hits = retriever.search("период", mode="dense", codes=["tax"])
    merged = retriever.rerank("период", [*hits, *hits])
    assert [h["article_number"] for h in merged] == ["4", "3"]
    assert merged[0]["text"] == retriever.chunks["tax:ru:4:1"]["text"]


def test_context_adds_neighbouring_paragraphs_in_the_order_of_the_law(monkeypatch):
    chunks = [chunk(f"tax:ru:{a}:{p}", f"{a}.{p}" * 10) for a in "1234" for p in "123"]
    retriever = Retriever(chunks, FakeEmbedder(), FakeStore([]), BM25Index(chunks))
    hits = [{**chunks[i], "matched_text": "part"} for i in (1, 3, 6, 9)]
    found = [h["chunk_id"][7:] for h in retriever.with_context(hits)]
    assert found == ["1:1", "1:2", "1:3", "2:1", "2:2", "2:3", "3:1", "3:2", "3:3", "4:1"]
    monkeypatch.setattr("legal_rag.retrieval.CONTEXT_CHARS", 30)
    assert len(retriever.with_context(hits)) == 5
    assert retriever.with_context([]) == []


def test_unknown_mode():
    with pytest.raises(ValueError):
        make()[0].search("x", mode="magic")


@pytest.mark.parametrize(
    ("question", "language", "added"),
    [
        ("Ставка НДС?", "ru", "налог на добавленную стоимость"),
        ("Работаю на упрощёнке", "ru", "упрощенной декларации"),
        ("ҚҚС-ты қашан төлеу керек?", "kk", "қосылған құн салығы"),
    ],
)
def test_abbreviations_are_spelled_out(question, language, added):
    expanded = expand(question, language)
    assert expanded.startswith(question) and added in expanded


def test_words_that_only_contain_an_abbreviation_are_left_alone():
    assert expand("Тип договора и принцип", "ru") == "Тип договора и принцип"


def test_search_uses_the_glossary_unless_disabled():
    chunks = [*CHUNKS, chunk("tax:ru:503:1", "Налог на добавленную стоимость 16 процентов")]
    retriever = Retriever(chunks, FakeEmbedder(), FakeStore([]), BM25Index(chunks))
    assert retriever.search("НДС?", mode="bm25")[0]["article_number"] == "503"
    assert retriever.search("НДС?", mode="bm25", expand_terms=False) == []
