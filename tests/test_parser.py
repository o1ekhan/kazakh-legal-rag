from pathlib import Path

import pytest

from legal_rag.parser import parse_act

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def ru():
    return {a.number: a for a in parse_act((FIXTURES / "act_ru.html").read_text("utf-8"))}


@pytest.fixture(scope="module")
def kk():
    return {a.number: a for a in parse_act((FIXTURES / "act_kk.html").read_text("utf-8"))}


def numbers(article):
    return [p.number for p in article.paragraphs]


def test_articles_in_order(ru, kk):
    assert list(ru) == ["1", "54-1", "147", "148"]
    assert list(kk) == ["1", "54-1", "147"]


def test_titles_and_anchors(ru, kk):
    assert ru["1"].title == "Основные понятия, используемые в настоящем Кодексе"
    assert ru["1"].anchor == "z1"
    assert ru["148"].anchor == "z312"
    assert kk["1"].title == "Осы Кодексте пайдаланылатын негізгі ұғымдар"
    assert kk["147"].anchor == "z147"


def test_chapter_from_multiline_heading(ru, kk):
    assert ru["1"].chapter == "Глава 1. ОСНОВНЫЕ ПОЛОЖЕНИЯ"
    assert kk["1"].chapter == "1-тарау. НЕГІЗГІ ЕРЕЖЕЛЕР"
    assert kk["147"].chapter == "2-тарау. МӘМІЛЕЛЕР"


def test_chapter_and_article_in_one_heading(ru):
    assert ru["147"].chapter == "Глава 4. Сделки"
    assert ru["147"].title == "Понятие сделки"


def test_subheading_does_not_replace_chapter(ru):
    assert ru["148"].chapter == "Глава 4. Сделки"


def test_numbered_paragraphs(ru, kk):
    assert numbers(ru["1"]) == ["1", "1-1", "2"]
    assert numbers(kk["1"]) == ["1", "2"]


def test_subparagraphs_and_continuations_stay_with_their_paragraph(ru):
    first, inserted, _ = ru["1"].paragraphs
    assert first.text == (
        "1. В настоящем Кодексе используются следующие основные понятия:\n"
        "1) гражданская служба – профессиональная деятельность гражданских служащих;"
    )
    assert inserted.text == (
        "1-1. Дополнительный пункт со ссылкой на статью 52 настоящего Кодекса.\n"
        "Вторая часть дополнительного пункта."
    )


def test_editorial_notes_are_dropped(ru, kk):
    text = "\n".join(p.text for a in [*ru.values(), *kk.values()] for p in a.paragraphs)
    for marker in ("ИЗПИ", "РЦПИ", "ЗҚАИ", "Сноска", "Ескерту", "исключен", "предусматривается"):
        assert marker not in text


def test_legal_note_is_kept(ru):
    assert ru["148"].paragraphs[0].text == (
        "Примечание. Пояснение, которое является частью закона."
    )


def test_repealed_article_has_no_paragraphs(ru, kk):
    assert ru["54-1"].paragraphs == ()
    assert kk["54-1"].paragraphs == ()


def test_unnumbered_article_keeps_table_rows(ru):
    (only,) = ru["147"].paragraphs
    assert only.number is None
    assert only.text.splitlines()[1:] == ["1. | Здания", "2. | Сооружения"]


def test_signature_is_not_law_text(ru, kk):
    assert "Президент" not in ru["148"].paragraphs[-1].text
    assert "Президенті" not in kk["147"].paragraphs[-1].text


def test_numbering_that_goes_back_is_a_continuation():
    html = (
        "<article><h3>Статья 5. Тест</h3><p>1. Первый.</p><p>2. Изложить так:</p>"
        "<p>1. Вложенный.</p><p>3. Третий.</p></article>"
    )
    (article,) = parse_act(html)
    assert numbers(article) == ["1", "2", "3"]
    assert article.paragraphs[1].text == "2. Изложить так:\n1. Вложенный."


def test_document_without_articles_is_an_error():
    with pytest.raises(ValueError):
        parse_act("<html><body>challenge</body></html>")


def test_repealed_items_in_plain_text_are_dropped():
    html = (
        "<article><h3>Статья 5. Тест</h3><p>1. Первый:</p><p>1) норма;</p>"
        "<p>2) исключен Законом РК от 01.03.2011 № 414-IV.</p>"
        "<p>2. - 6. Исключены Законом РК от 02.03.1998 № 211.</p>"
        "<p>7. Исключение из реестра производится судом.</p></article>"
    )
    (article,) = parse_act(html)
    assert numbers(article) == ["1", "7"]
    assert article.paragraphs[0].text == "1. Первый:\n1) норма;"


def test_editorial_note_without_red_markup_is_dropped():
    html = "<article><h3>Статья 5. Тест</h3><p>Норма.</p><p>Примечание ИЗПИ!</p></article>"
    (article,) = parse_act(html)
    assert article.paragraphs[0].text == "Норма."


def test_missing_dot_after_the_next_number():
    html = (
        "<article><h3>Статья 5. Тест</h3><p>3. Третий.</p><p>4 Определение дохода.</p>"
        "<p>10 Процентов достаточно.</p></article>"
    )
    (article,) = parse_act(html)
    assert numbers(article) == ["3", "4"]
