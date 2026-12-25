"""Retrieval metrics on the evaluation set, at the level of articles.

Results on questions that nobody has reviewed are only a development signal, so
they need --allow-draft and are labelled as preliminary.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from legal_rag.retrieval import MODES, load_retriever
from legal_rag.review import read_questions

DEPTH = 10
CUTOFFS = (1, 3, 5, 10)
# Several paragraphs of one article may be found; fetch enough to rank ten articles.
HITS = 40


def ranked_articles(hits: Sequence[dict]) -> list[tuple[str, str]]:
    return list(dict.fromkeys((hit["code_key"], hit["article_number"]) for hit in hits))[:DEPTH]


def recall_at(relevant: set, ranking: Sequence, k: int) -> float:
    return len(relevant & set(ranking[:k])) / len(relevant)


def reciprocal_rank(relevant: set, ranking: Sequence) -> float:
    return next((1 / rank for rank, item in enumerate(ranking, 1) if item in relevant), 0.0)


def summarize(results: Sequence[dict]) -> dict[str, float]:
    summary = {
        f"recall@{k}": mean(recall_at(r["relevant"], r["ranking"], k) for r in results)
        for k in CUTOFFS
    }
    summary["mrr@10"] = mean(reciprocal_rank(r["relevant"], r["ranking"]) for r in results)
    return summary


def select_questions(questions: Sequence[dict], allow_draft: bool) -> list[dict]:
    allowed = {"approved", "draft"} if allow_draft else {"approved"}
    selected = [q for q in questions if q["status"] in allowed]
    pending = sum(q["status"] == "draft" for q in questions)
    if pending and not allow_draft:
        raise SystemExit(f"{pending} questions are not reviewed yet: see legal_rag.review")
    return selected


class CachedStore:
    """Modes share the dense results, so ask the cloud once per question."""

    def __init__(self, store) -> None:
        self.store, self.cache = store, {}

    def search(self, vector: list[float], limit: int, filter: str) -> list[dict]:
        key = (tuple(vector), limit, filter)
        if key not in self.cache:
            self.cache[key] = self.store.search(vector, limit, filter)
        return self.cache[key]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--no-expansion", action="store_true", help="ablation: no glossary")
    parser.add_argument("--output", type=Path, help="write per-question results as JSON lines")
    args = parser.parse_args()

    questions = select_questions(read_questions(), args.allow_draft)
    answerable = [q for q in questions if q["articles"]]
    draft = sum(q["status"] == "draft" for q in answerable)
    if draft:
        print(f"PRELIMINARY: {draft} of {len(answerable)} questions have unreviewed labels")

    retriever = load_retriever(reranker="rerank" in args.modes)
    retriever.store = CachedStore(retriever.store)
    rows = []
    for mode in args.modes:
        for q in answerable:
            hits = retriever.search(
                q["question"],
                HITS,
                language=q["language"],
                mode=mode,
                expand_terms=not args.no_expansion,
            )
            relevant = {(q["code_key"], article) for article in q["articles"]}
            ranking = ranked_articles(hits)
            rows.append({"mode": mode, "question": q, "relevant": relevant, "ranking": ranking})

    print("mode    lang   n  " + "  ".join(f"R@{k:<4}" for k in CUTOFFS) + "  MRR@10")
    for mode in args.modes:
        for language in ("all", "ru", "kk"):
            group = [
                r for r in rows
                if r["mode"] == mode and language in ("all", r["question"]["language"])
            ]  # fmt: skip
            if group:
                values = "  ".join(f"{value:.3f} " for value in summarize(group).values())
                print(f"{mode:7} {language:4} {len(group):3}  {values}")
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="\n") as file:
            for r in rows:
                record = {**r, "question": r["question"]["id"], "relevant": sorted(r["relevant"])}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
