"""Chat interface: answers with citations, or plain search when no LLM is configured."""

import logging
import re

import streamlit as st

from legal_rag.config import LLMSettings
from legal_rag.passages import reference
from legal_rag.sources import SOURCES

MAX_QUESTION_CHARS = 1000
SOURCES_SHOWN = 5
CODE_NAMES = {source.key: source.names["ru"] for source in SOURCES}
PIPELINES = {"rag": "Обычный RAG", "agent": "Агент"}
SUGGESTIONS = [
    "Сколько дней оплачиваемого отпуска положено в год?",
    "ҚҚС неше пайыз?",
    "На какой максимальный срок можно выдать доверенность?",
    "Жүкті қызметкерді түнгі ауысымға қоюға бола ма?",
]


@st.cache_resource(show_spinner="Загружаю модели и корпус. Первый запуск занимает до минуты.")
def get_retriever():
    import torch

    from legal_rag.retrieval import load_retriever

    # The reranker is too slow for a chat without a GPU.
    return load_retriever(reranker=torch.cuda.is_available())


@st.cache_resource
def get_llm(settings: LLMSettings):
    from legal_rag.llm import ChatModel

    return ChatModel(settings)


def llm_settings() -> LLMSettings | None:
    try:
        return LLMSettings.from_env()
    except RuntimeError:
        return None


def plain(text: str) -> str:
    """Show the wording of the law literally, not as Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-!|<>~$:])", r"\\\1", text).replace("\n", "  \n")


def find_sources(question: str, codes: list[str]) -> dict:
    retriever = get_retriever()
    mode = "rerank" if retriever.reranker else "hybrid"
    hits = retriever.search(question, SOURCES_SHOWN, codes, mode=mode)
    sources = [
        {
            "title": f"{reference(hit)}. {hit['article_title']}",
            "url": hit["source_url"],
            "text": hit["matched_text"],
            "edition": hit["edition_date"],
        }
        for hit in hits
    ]
    text = "Найденные статьи:" if sources else "Ничего не найдено. Попробуйте другие слова."
    return {"role": "assistant", "content": text, "sources": sources}


def generate_answer(question: str, codes: list[str], pipeline: str, settings: LLMSettings) -> dict:
    from legal_rag.agent import LegalAgent
    from legal_rag.rag import RagPipeline

    retriever, llm = get_retriever(), get_llm(settings)
    mode = "rerank" if retriever.reranker else "hybrid"
    if pipeline == "agent":
        answer = LegalAgent(retriever, llm, mode).ask(question)
    else:
        answer = RagPipeline(retriever, llm, mode).ask(question, tuple(codes))
    sources = [
        {
            "title": citation.reference,
            "url": citation.url,
            "text": retriever.chunks[citation.chunk_id]["text"][:3000],
            "edition": retriever.chunks[citation.chunk_id]["edition_date"],
        }
        for citation in answer.citations
    ]
    return {"role": "assistant", "content": plain(answer.text), "sources": sources}


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(plain(source["title"])):
                st.markdown(plain(source["text"]))
                st.caption(f"Редакция от {source['edition']}")
                st.link_button("Открыть на adilet.zan.kz", source["url"])


st.set_page_config(page_title="Законы РК: поиск и ответы", page_icon=":material/gavel:")
st.title("Вопросы по законам Казахстана")
st.caption(
    "Трудовой и Налоговый кодексы, Гражданский кодекс (Общая часть). "
    "Спрашивайте на русском или казахском · Сұрақты қазақша да қоюға болады"
)

settings = llm_settings()
with st.sidebar:
    st.header("Настройки")
    pipeline = "rag"
    if settings:
        pipeline = st.segmented_control(
            "Режим ответа", list(PIPELINES), format_func=PIPELINES.get, default="rag", required=True
        )
    else:
        st.info("Задайте LLM_API_KEY в .env, чтобы получать ответы.", title="Только поиск")
    codes = st.pills(
        "Где искать",
        list(CODE_NAMES),
        format_func=CODE_NAMES.get,
        selection_mode="multi",
        disabled=pipeline == "agent",
        help="Если ничего не выбрано, поиск идёт по всем кодексам. Агент выбирает кодекс сам.",
    )
    st.caption(
        "Это не юридическая консультация. Проверяйте норму в официальном тексте. "
        "Источник: НЦПС «Әділет», adilet.zan.kz."
    )

messages = st.session_state.setdefault("messages", [])
prompt = st.chat_input(
    "Задайте вопрос о законе", max_chars=MAX_QUESTION_CHARS, submit_mode="disable"
)
if not messages:
    slot = st.empty()
    prompt = prompt or slot.pills("Примеры вопросов", SUGGESTIONS)
    if prompt:
        slot.empty()

for message in messages:
    show(message)

if prompt:
    messages.append({"role": "user", "content": plain(prompt)})
    show(messages[-1])
    try:
        with st.spinner("Ищу в кодексах"):
            if settings:
                reply = generate_answer(prompt, codes, pipeline, settings)
            else:
                reply = find_sources(prompt, codes)
    except Exception:
        # Details may contain the address of the database, so they go to the log only.
        logging.getLogger(__name__).exception("Request failed")
        st.error(
            "Проверьте подключение к Zilliz и LLM и настройки в .env.",
            title="Не удалось получить ответ",
        )
        st.stop()
    messages.append(reply)
    show(reply)
