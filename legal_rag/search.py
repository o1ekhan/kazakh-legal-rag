"""Search the corpus from the command line and compare retrieval modes."""

from __future__ import annotations

import argparse

from legal_rag.passages import reference
from legal_rag.retrieval import CODE_KEYS, MODES, load_retriever
from legal_rag.sources import LANGUAGES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="hybrid")
    parser.add_argument("--code", choices=CODE_KEYS, action="append", default=[])
    parser.add_argument("--language", choices=["auto", "any", *LANGUAGES], default="auto")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    modes = MODES if args.mode == "all" else (args.mode,)
    language = None if args.language == "any" else args.language
    retriever = load_retriever(reranker="rerank" in modes)
    for question in args.questions:
        print(f"\n# {question}")
        for mode in modes:
            hits = retriever.search(question, args.limit, args.code, language, mode)
            print(f"[{mode}]")
            for hit in hits:
                print(f"  {hit['score']:.3f}  {reference(hit)}. {hit['article_title'][:80]}")


if __name__ == "__main__":
    main()
