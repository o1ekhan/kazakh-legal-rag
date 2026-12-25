"""Build data/parsed/corpus.jsonl: one chunk per paragraph (пункт / тармақ)."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from pathlib import Path

from legal_rag.fetch import RAW_DIR, PoliteFetcher, load_document
from legal_rag.parser import Article, parse_act
from legal_rag.sources import LANGUAGES, SOURCES, Source

CORPUS_PATH = Path("data/parsed/corpus.jsonl")


def edition_date(document: dict) -> str:
    # Adilet stores local midnight (UTC+6) as UTC: 2026-09-05T18:00Z is 6 September.
    moment = datetime.fromisoformat(document["end_date"].replace("Z", "+00:00"))
    return (moment + timedelta(hours=6)).date().isoformat()


def build_chunks(
    source: Source, language: str, edition: str, articles: Iterable[Article]
) -> list[dict]:
    chunks = []
    for article in articles:
        url = source.page_url(language) + (f"#{article.anchor}" if article.anchor else "")
        for paragraph in article.paragraphs:
            chunks.append(
                {
                    "chunk_id": f"{source.key}:{language}:{article.number}:{paragraph.number or 0}",
                    "code_key": source.key,
                    "code_name": source.names[language],
                    "code_language": language,
                    "chapter": article.chapter,
                    "article_number": article.number,
                    "article_title": article.title,
                    "paragraph_number": paragraph.number,
                    "edition_date": edition,
                    "source_url": url,
                    "text": paragraph.text,
                }
            )
    return chunks


def validate(chunks: list[dict]) -> None:
    required = ("chapter", "article_title", "text")
    seen = set()
    for chunk in chunks:
        missing = [field for field in required if not chunk[field]]
        if missing:
            raise ValueError(f"{chunk['chunk_id']}: empty {', '.join(missing)}")
        date.fromisoformat(chunk["edition_date"])
        if chunk["chunk_id"] in seen:
            raise ValueError(f"Duplicate chunk {chunk['chunk_id']}")
        seen.add(chunk["chunk_id"])


def language_differences(chunks: Iterable[dict]) -> dict[str, dict[str, list[str]]]:
    """Paragraphs present in only one language; both versions should be numbered alike."""
    present: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for chunk in chunks:
        reference = f"{chunk['article_number']}:{chunk['paragraph_number'] or 0}"
        present[chunk["code_key"]][chunk["code_language"]].add(reference)
    return {
        key: {"ru": sorted(by["ru"] - by["kk"]), "kk": sorted(by["kk"] - by["ru"])}
        for key, by in present.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=CORPUS_PATH)
    args = parser.parse_args()

    fetcher = PoliteFetcher()
    corpus: list[dict] = []
    print("code           lang edition     articles repealed chunks  median   p95    max (chars)")
    for source in SOURCES:
        for language in LANGUAGES:
            document = load_document(fetcher, source, language, args.raw_dir)
            articles = parse_act(document["text_content"])
            chunks = build_chunks(source, language, edition_date(document), articles)
            corpus.extend(chunks)
            sizes = sorted(len(chunk["text"]) for chunk in chunks)
            print(
                f"{source.key:14} {language:4} {edition_date(document)} {len(articles):9}"
                f" {sum(not a.paragraphs for a in articles):8} {len(chunks):6}"
                f" {statistics.median(sizes):7.0f} {sizes[int(len(sizes) * 0.95)]:5} {sizes[-1]:6}"
            )
    validate(corpus)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in corpus:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"total {len(corpus)} chunks -> {args.output}")
    for key, only in language_differences(corpus).items():
        for language in LANGUAGES:
            print(f"{key} only in {language}: {len(only[language])} {only[language][:25]}")


if __name__ == "__main__":
    main()
