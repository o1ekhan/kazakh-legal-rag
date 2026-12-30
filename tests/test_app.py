from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "streamlit_app.py")
CHUNK = {
    "chunk_id": "labour:ru:88:0",
    "code_key": "labour",
    "code_name": "Трудовой кодекс РК",
    "code_language": "ru",
    "article_number": "88",
    "article_title": "Отпуск",
    "paragraph_number": None,
    "edition_date": "2026-09-06",
    "source_url": "https://adilet.zan.kz/rus/docs/K1500000414#z88",
    "text": "Отпуск * 24 дня",
    "matched_text": "Отпуск * 24 дня",
}


class FakeRetriever:
    reranker = None
    chunks = {CHUNK["chunk_id"]: CHUNK}

    def __init__(self):
        self.calls = []

    def search(self, question, limit, codes=(), language="auto", mode="hybrid"):
        self.calls.append((question, list(codes)))
        return [CHUNK]

    def with_context(self, hits):
        return hits


@pytest.fixture
def retriever(monkeypatch):
    st.cache_resource.clear()
    fake = FakeRetriever()
    monkeypatch.setattr("legal_rag.retrieval.load_retriever", lambda reranker: fake)
    monkeypatch.setattr("legal_rag.config.load_dotenv", lambda: None)
    for name in ("LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    yield fake
    st.cache_resource.clear()


def test_search_only_without_llm_key(retriever):
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.sidebar.info
    app.chat_input[0].set_value("Сколько длится отпуск?").run()
    assert not app.exception
    assert app.expander[0].label == "Трудовой кодекс РК, ст. 88. Отпуск"
    assert "24 дня" in app.expander[0].markdown[0].value
    assert retriever.calls == [("Сколько длится отпуск?", [])]


def test_answer_with_citations(retriever, monkeypatch):
    class FakeModel:
        def __init__(self, settings):
            pass

        def complete(self, system, user):
            return "24 дня [1]."

    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setattr("legal_rag.llm.ChatModel", FakeModel)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.chat_input[0].set_value("Сколько длится отпуск?").run()
    assert not app.exception
    assert "ст. 88" in app.chat_message[1].markdown[0].value
    assert app.expander[0].label == "Трудовой кодекс РК, ст. 88"


def test_failure_does_not_leak_details(retriever, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("https://secret-cluster.example")

    monkeypatch.setattr(FakeRetriever, "search", fail)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.chat_input[0].set_value("Вопрос?").run()
    assert app.error
    assert "secret-cluster" not in app.error[0].value
