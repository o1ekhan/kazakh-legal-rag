import pytest

from legal_rag.evaluate import (
    ranked_articles,
    recall_at,
    reciprocal_rank,
    select_questions,
    summarize,
)
from legal_rag.review import apply_verdicts, read_questions

A, B, C = ("tax", "1"), ("tax", "2"), ("labour", "1")


def test_articles_are_ranked_once_and_codes_are_distinct():
    hits = [{"code_key": k, "article_number": a} for k, a in (A, A, C, B)]
    assert ranked_articles(hits) == [A, C, B]


def test_metrics():
    assert recall_at({B}, [A, B], 1) == 0
    assert recall_at({A, B}, [A, C, B], 2) == 0.5
    assert reciprocal_rank({B}, [A, B]) == 0.5
    assert reciprocal_rank({B}, [A, C]) == 0
    summary = summarize(
        [{"relevant": {A}, "ranking": [A]}, {"relevant": {B}, "ranking": [A, B]}]
    )
    assert summary["recall@1"] == 0.5
    assert summary["recall@3"] == 1
    assert summary["mrr@10"] == 0.75


def test_unreviewed_questions_block_final_metrics():
    questions = [{"status": "approved"}, {"status": "draft"}, {"status": "rejected"}]
    with pytest.raises(SystemExit, match="1 questions"):
        select_questions(questions, allow_draft=False)
    assert len(select_questions(questions, allow_draft=True)) == 2


def question(id_="q1", **changes):
    return {"id": id_, "code_key": "tax", "articles": ["1"], "status": "draft", **changes}


def test_verdicts():
    rows = [
        {"id": "ok", "verdict": "OK "},
        {"id": "fix", "verdict": "fix", "correct_articles": "2, 3", "code_key": "labour"},
        {"id": "drop", "verdict": "drop"},
        {"id": "skip", "verdict": ""},
    ]
    done = {q["id"]: q for q in apply_verdicts([question(r["id"]) for r in rows], rows)}
    assert done["ok"]["status"] == "approved"
    assert done["fix"]["articles"] == ["2", "3"] and done["fix"]["code_key"] == "labour"
    assert done["drop"]["status"] == "rejected"
    assert done["skip"]["status"] == "draft"


@pytest.mark.parametrize("row", [{"verdict": "yes"}, {"verdict": "fix", "correct_articles": ""}])
def test_unclear_verdicts_are_errors(row):
    with pytest.raises(ValueError):
        apply_verdicts([question()], [{"id": "q1", **row}])


def test_question_file_is_bilingual_and_consistent():
    questions = read_questions()
    assert len({q["id"] for q in questions}) == len(questions) == 100
    pairs = {}
    for q in questions:
        pairs.setdefault(q["id"][:-3], []).append(q)
    for ru, kk in pairs.values():
        assert (ru["language"], kk["language"]) == ("ru", "kk")
        assert bool(ru["code_key"]) == bool(ru["articles"])
