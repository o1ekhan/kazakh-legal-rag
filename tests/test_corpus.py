import pytest

from legal_rag.corpus import build_chunks, edition_date, language_differences, validate
from legal_rag.parser import Article, Paragraph
from legal_rag.sources import SOURCES

LABOUR = SOURCES[0]


def chunks(language="ru", numbers=("1", "2-1", None)):
    paragraphs = tuple(Paragraph(n, f"text {n}") for n in numbers)
    article = Article("52", "Title", "Chapter", "z52", paragraphs)
    return build_chunks(LABOUR, language, "2026-09-06", [article])


def test_one_chunk_per_paragraph_with_metadata():
    first, inserted, unnumbered = chunks()
    assert first == {
        "chunk_id": "labour:ru:52:1",
        "code_key": "labour",
        "code_name": "Трудовой кодекс РК",
        "code_language": "ru",
        "chapter": "Chapter",
        "article_number": "52",
        "article_title": "Title",
        "paragraph_number": "1",
        "edition_date": "2026-09-06",
        "source_url": "https://adilet.zan.kz/rus/docs/K1500000414#z52",
        "text": "text 1",
    }
    assert inserted["chunk_id"] == "labour:ru:52:2-1"
    assert unnumbered["paragraph_number"] is None


def test_kazakh_chunks_link_to_the_kazakh_page():
    assert chunks("kk")[0]["source_url"].startswith("https://adilet.zan.kz/kaz/docs/")


def test_edition_date_uses_local_midnight():
    assert edition_date({"end_date": "2026-09-05T18:00:00.000Z"}) == "2026-09-06"


def test_validate_rejects_duplicates_and_empty_fields():
    validate(chunks())
    with pytest.raises(ValueError, match="Duplicate"):
        validate(chunks() + chunks())
    with pytest.raises(ValueError, match="empty chapter"):
        validate([{**chunks()[0], "chapter": ""}])


def test_language_differences():
    both = chunks("ru", ("1", "2")) + chunks("kk", ("1", "3"))
    assert language_differences(both) == {"labour": {"ru": ["52:2"], "kk": ["52:3"]}}
