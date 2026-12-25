"""Human review of the evaluation questions.

`export` writes a spreadsheet with the text of the expected article next to every
question. The reviewer fills in `verdict`; `import` copies the decisions back.
Only this step can mark a question as approved.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from legal_rag.index import read_corpus

QUESTIONS_PATH = Path("data/eval/questions.jsonl")
REVIEW_PATH = Path("data/eval/review.csv")
COLUMNS = (
    "id", "question", "code_key", "articles", "expected_text",
    "verdict", "correct_articles", "comment",
)  # fmt: skip
STATUS = {"ok": "approved", "fix": "approved", "drop": "rejected", "": None}


def read_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_questions(questions: Sequence[dict], path: Path = QUESTIONS_PATH) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for question in questions:
            file.write(json.dumps(question, ensure_ascii=False) + "\n")


def expected_text(question: dict, chunks: Sequence[dict]) -> str:
    if not question["articles"]:
        return "НЕТ ОТВЕТА В КОРПУСЕ: ассистент должен отказаться отвечать"
    found = [
        chunk
        for chunk in chunks
        if chunk["code_key"] == question["code_key"]
        and chunk["code_language"] == question["language"]
        and chunk["article_number"] in question["articles"]
    ]
    if {chunk["article_number"] for chunk in found} != set(question["articles"]):
        raise ValueError(f"{question['id']}: expected article is not in the corpus")
    return f"{found[0]['article_title']}\n" + "\n".join(c["text"][:400] for c in found)[:1500]


def apply_verdicts(questions: Sequence[dict], rows: Sequence[dict]) -> list[dict]:
    decisions = {row["id"]: row for row in rows}
    result = []
    for question in questions:
        row = decisions.get(question["id"], {})
        verdict = (row.get("verdict") or "").strip().lower()
        if verdict not in STATUS:
            raise ValueError(f"{question['id']}: verdict must be ok, fix or drop, not {verdict!r}")
        updated = dict(question)
        if verdict:
            updated["status"] = STATUS[verdict]
        if verdict == "fix":
            articles = (row.get("correct_articles") or "").replace(",", " ").split()
            if not articles:
                raise ValueError(f"{question['id']}: 'fix' needs correct_articles")
            updated["articles"] = articles
            updated["code_key"] = row.get("code_key") or question["code_key"]
        result.append(updated)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "import"])
    action = parser.parse_args().action
    questions = read_questions()
    if action == "export":
        if REVIEW_PATH.exists():
            raise SystemExit(f"{REVIEW_PATH} exists and may contain decisions; move it first")
        chunks = read_corpus()
        # A BOM and semicolons make Excel open Cyrillic text correctly.
        with REVIEW_PATH.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS, delimiter=";", restval="")
            writer.writeheader()
            for q in questions:
                writer.writerow(
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "code_key": q["code_key"] or "",
                        "articles": " ".join(q["articles"]),
                        "expected_text": expected_text(q, chunks),
                    }
                )
        print(f"{len(questions)} questions -> {REVIEW_PATH}")
        return
    with REVIEW_PATH.open(encoding="utf-8-sig", newline="") as file:
        questions = apply_verdicts(questions, list(csv.DictReader(file, delimiter=";")))
    known = {(c["code_key"], c["article_number"]) for c in read_corpus()}
    for q in questions:
        unknown = [a for a in q["articles"] if (q["code_key"], a) not in known]
        if unknown:
            raise ValueError(f"{q['id']}: no such article in {q['code_key']}: {unknown}")
    write_questions(questions)
    print(dict(Counter(question["status"] for question in questions)))


if __name__ == "__main__":
    main()
