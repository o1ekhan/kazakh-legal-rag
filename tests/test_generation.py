import pytest

from legal_rag.generation import MAX_SOURCE_CHARS, answer_question, build_prompt


def hit(article, paragraph="1", language="ru", text="Текст нормы.", matched=None):
    kazakh = language == "kk"
    return {
        "chunk_id": f"labour:{language}:{article}:{paragraph}",
        "code_name": "ҚР Еңбек кодексі" if kazakh else "Трудовой кодекс РК",
        "code_language": language,
        "article_number": article,
        "article_title": "Заголовок",
        "paragraph_number": paragraph,
        "source_url": f"https://adilet.zan.kz/{'kaz' if kazakh else 'rus'}/docs/K1#z{article}",
        "text": text,
        "matched_text": matched or text,
    }


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def test_numbers_become_references_with_links():
    llm = FakeLLM("Отпуск не менее 24 дней [1]. Он оплачивается [1, 2].")
    answer = answer_question(llm, "Сколько длится отпуск?", [hit("88", None), hit("92", "3")])
    assert answer.text == (
        "Отпуск не менее 24 дней (Трудовой кодекс РК, ст. 88). Он оплачивается "
        "(Трудовой кодекс РК, ст. 88; Трудовой кодекс РК, ст. 92, п. 3)."
    )
    assert [c.chunk_id for c in answer.citations] == ["labour:ru:88:None", "labour:ru:92:3"]
    assert answer.citations[1].url.endswith("#z92")
    assert not answer.refused


def test_kazakh_question_gets_kazakh_prompt_and_references():
    llm = FakeLLM("Демалыс 24 күн [1].")
    answer = answer_question(llm, "Еңбек демалысы қанша күн?", [hit("88", "1", "kk")])
    assert "на казахском языке" in llm.calls[0][0]
    assert "(ҚР Еңбек кодексі, 88-бап, 1-тармақ)" in answer.text


@pytest.mark.parametrize("reply", ["NOT_FOUND", "", "Ответ без ссылок.", "Выдуманный источник [7]."])
def test_unsupported_answers_are_refused(reply):
    answer = answer_question(FakeLLM(reply), "Сколько стоит биткоин?", [hit("1")])
    assert answer.refused
    assert answer.citations == ()
    assert answer.text == "В найденных статьях нет ответа на этот вопрос."


@pytest.mark.parametrize("marker", ["【1】", "【1†L2-L5】", " [1]"])
def test_citation_brackets_of_different_models_are_understood(marker):
    answer = answer_question(FakeLLM(f"Верно{marker}."), "Вопрос?", [hit("1")])
    assert answer.text == "Верно (Трудовой кодекс РК, ст. 1, п. 1)."
    assert not answer.refused


def test_range_of_sources_is_expanded():
    hits = [hit("1"), hit("2"), hit("3")]
    answer = answer_question(FakeLLM("Верно [1–2]. Да [3]."), "Вопрос?", hits)
    assert [c.chunk_id.split(":")[2] for c in answer.citations] == ["1", "2", "3"]
    assert "–" not in answer.text


def test_unknown_source_number_is_removed():
    answer = answer_question(FakeLLM("Верно [1]. Неверно [9]."), "Вопрос?", [hit("1")])
    assert answer.text == "Верно (Трудовой кодекс РК, ст. 1, п. 1). Неверно."
    assert len(answer.citations) == 1


def test_no_hits_refuses_without_calling_the_model():
    llm = FakeLLM("что угодно [1]")
    assert answer_question(llm, "Сұрақ қандай?", []).text.startswith("Табылған")
    assert llm.calls == []


def test_huge_paragraph_is_reduced_to_the_matched_passage():
    text = "1. Понятия:\n" + "\n".join(f"{i}) понятие {i};" for i in range(2000))
    assert len(text) > MAX_SOURCE_CHARS
    prompt = build_prompt("Вопрос?", [hit("1", text=text, matched="500) понятие 500;")])
    assert "1. Понятия:\n[…]\n500) понятие 500;" in prompt
    assert "понятие 700" not in prompt
