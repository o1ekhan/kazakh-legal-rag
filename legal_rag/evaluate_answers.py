"""Compare the answers of the baseline RAG and the agent on the evaluation set.

Citations are checked against the expected articles; whether the wording of an
answer is right still has to be judged by a person. Predictions are saved after
every question, so an interrupted run continues without paying for them again.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

from legal_rag.config import LLMSettings
from legal_rag.evaluate import select_questions
from legal_rag.generation import Answer
from legal_rag.retrieval import MODES
from legal_rag.review import read_questions

PIPELINES = ("rag", "agent")


class CountingLLM:
    def __init__(self, llm) -> None:
        self.llm, self.calls = llm, 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.llm.complete(system, user)


def score(question: dict, cited: Sequence[tuple[str, str]], refused: bool) -> dict:
    relevant = {(question["code_key"], article) for article in question["articles"]}
    if not relevant:
        return {"correct_refusal": float(refused)}
    unique = set(cited)
    found = relevant & unique
    return {
        "false_refusal": float(refused),
        "citation_recall": len(found) / len(relevant),
        # A refusal cites nothing, so it has no precision.
        "citation_precision": len(found) / len(unique) if unique else None,
    }


def summarize(rows: Sequence[dict]) -> dict[str, float]:
    names = ("citation_precision", "citation_recall", "false_refusal", "correct_refusal")
    summary = {}
    for name in names:
        values = [row["scores"][name] for row in rows if row["scores"].get(name) is not None]
        if values:
            summary[name] = mean(values)
    summary["llm_calls"] = mean(row["llm_calls"] for row in rows)
    summary["seconds"] = mean(row["seconds"] for row in rows)
    return summary


def predict(question: dict, ask: Callable[[str], Answer], llm: CountingLLM) -> dict:
    llm.calls, started = 0, time.monotonic()
    answer = ask(question["question"])
    cited = [tuple(c.chunk_id.split(":")[i] for i in (0, 2)) for c in answer.citations]
    return {
        "id": question["id"],
        "question": question["question"],
        "answer": answer.text,
        "refused": answer.refused,
        "cited": cited,
        "llm_calls": llm.calls,
        "seconds": round(time.monotonic() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES))
    parser.add_argument("--mode", choices=MODES, default="rerank")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--output-dir", type=Path, default=Path("data/eval"))
    args = parser.parse_args()

    settings = LLMSettings.from_env()
    questions = select_questions(read_questions(), args.allow_draft)[: args.limit]
    if any(q["status"] == "draft" for q in questions):
        print("PRELIMINARY: some questions have unreviewed labels")

    from legal_rag.agent import LegalAgent
    from legal_rag.llm import ChatModel
    from legal_rag.rag import RagPipeline
    from legal_rag.retrieval import load_retriever

    retriever = load_retriever(reranker=args.mode == "rerank")
    model = settings.model.replace("/", "_").replace(":", "_")
    for name in args.pipelines:
        llm = CountingLLM(ChatModel(settings))
        pipeline = {"rag": RagPipeline, "agent": LegalAgent}[name](retriever, llm, args.mode)
        path = args.output_dir / f"answers_{name}_{args.mode}_{model}.jsonl"
        saved = {}
        if path.exists():
            with path.open(encoding="utf-8") as file:
                saved = {row["id"]: row for row in map(json.loads, file)}
        rows = []
        with path.open("a", encoding="utf-8", newline="\n") as file:
            for question in questions:
                row = saved.get(question["id"])
                if row is None or row["question"] != question["question"]:
                    row = predict(question, pipeline.ask, llm)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    file.flush()
                cited = [tuple(item) for item in row["cited"]]
                rows.append({**row, "scores": score(question, cited, row["refused"])})
        for language in ("all", "ru", "kk"):
            group = [r for r in rows if language == "all" or r["id"].endswith(language)]
            if group:
                values = "  ".join(f"{k}={v:.3f}" for k, v in summarize(group).items())
                print(f"{name:6} {language:4} n={len(group):3}  {values}")


if __name__ == "__main__":
    main()
