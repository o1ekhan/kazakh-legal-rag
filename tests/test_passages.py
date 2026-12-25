import pytest

from legal_rag.index import plan_sync
from legal_rag.passages import reference, split_chunk, split_corpus


def words(text):
    return len(text.split())


def chunk(text, **changes):
    return {
        "chunk_id": "labour:ru:52:1",
        "code_name": "Кодекс",
        "code_language": "ru",
        "article_number": "52",
        "article_title": "Заголовок",
        "paragraph_number": "1",
        "text": text,
        **changes,
    }


def test_reference_in_both_languages():
    assert reference(chunk("")) == "Кодекс, ст. 52, п. 1"
    assert reference(chunk("", paragraph_number=None)) == "Кодекс, ст. 52"
    assert reference(chunk("", code_language="kk")) == "Кодекс, 52-бап, 1-тармақ"


def test_short_paragraph_is_one_passage():
    (passage,) = split_chunk(chunk("1. Текст."), words, 50)
    assert passage.id == "labour:ru:52:1:0"
    assert passage.text == "1. Текст."
    assert passage.embedded_text == "Кодекс, ст. 52, п. 1. Заголовок\n1. Текст."


def test_long_list_is_split_between_items_and_repeats_the_lead():
    items = [f"{i}) раз два три четыре пять;" for i in range(1, 9)]
    text = "\n".join(["1. В случаях:", *items])
    passages = split_chunk(chunk(text), words, 32)
    assert len(passages) > 1
    assert "\n".join(p.text for p in passages) == text
    assert all(words(p.embedded_text) <= 32 for p in passages)
    assert all("1. В случаях:" in p.embedded_text for p in passages)
    assert "1. В случаях:" not in passages[1].text


def test_single_long_line_loses_nothing():
    text = "Первое предложение. " + " ".join(f"слово{i}" for i in range(60))
    passages = split_chunk(chunk(text), words, 20)
    assert " ".join(p.text.replace("\n", " ") for p in passages) == text
    assert all(words(p.embedded_text) <= 20 for p in passages)


def test_sync_uploads_only_changes_and_deletes_stale():
    passages = split_corpus([chunk("1. А."), chunk("2. Б.", chunk_id="labour:ru:52:2")], words, 50)
    stored = {p.id: p.content_hash for p in passages}
    assert plan_sync(passages, {}) == (passages, [])
    assert plan_sync(passages, stored) == ([], [])

    edited = split_corpus([chunk("1. Новый текст.")], words, 50)
    assert plan_sync(edited, stored) == (edited, ["labour:ru:52:2:0"])


def test_metadata_change_is_a_change():
    (old,) = split_chunk(chunk("1. А.", edition_date="2026-01-01"), words, 50)
    (new,) = split_chunk(chunk("1. А.", edition_date="2026-09-06"), words, 50)
    assert old.content_hash != new.content_hash


def test_sync_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        plan_sync(split_corpus([chunk("А"), chunk("Б")], words, 50), {})
