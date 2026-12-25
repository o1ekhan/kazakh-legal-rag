"""Embed the corpus and synchronise it with the vector collection.

Safe to run again at any time: unchanged passages are skipped, changed ones are
replaced, and passages that left the corpus are deleted. An interrupted run
continues from where it stopped.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from legal_rag.config import MilvusSettings
from legal_rag.corpus import CORPUS_PATH
from legal_rag.passages import Passage, split_corpus

BATCH = 256


def read_corpus(path: Path = CORPUS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
    if not chunks:
        raise ValueError(f"{path} is empty")
    return chunks


def plan_sync(
    passages: Sequence[Passage], stored: Mapping[str, str]
) -> tuple[list[Passage], list[str]]:
    """Return the passages to upload and the stored ids to delete."""
    current = {passage.id for passage in passages}
    if len(current) != len(passages):
        raise ValueError("Passage ids are not unique")
    changed = [p for p in passages if stored.get(p.id) != p.content_hash]
    return changed, sorted(stored.keys() - current)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    args = parser.parse_args()

    # Imported late: loading torch takes seconds, and --help should not need it.
    from legal_rag.embeddings import Embedder
    from legal_rag.store import VectorStore

    chunks = read_corpus(args.corpus)
    store = VectorStore(MilvusSettings.from_env())
    embedder = Embedder()
    passages = split_corpus(chunks, embedder.count_tokens, embedder.max_tokens)
    longest = max(embedder.count_tokens(p.embedded_text) for p in passages)
    print(f"{len(chunks)} chunks -> {len(passages)} passages, longest {longest} tokens")
    if longest > embedder.max_tokens:
        raise ValueError(f"A passage exceeds {embedder.max_tokens} tokens and would be truncated")

    store.ensure_collection(embedder.dimension)
    upload, stale = plan_sync(passages, store.hashes())
    print(f"upload {len(upload)}, delete {len(stale)}, unchanged {len(passages) - len(upload)}")
    # Similar lengths together: less padding, faster batches.
    upload.sort(key=lambda p: len(p.embedded_text))
    started = time.monotonic()
    for start in range(0, len(upload), BATCH):
        batch = upload[start : start + BATCH]
        store.upsert(batch, embedder.embed_passages([p.embedded_text for p in batch]))
        if start // BATCH % 10 == 0:
            print(f"  {start + len(batch)}/{len(upload)} {time.monotonic() - started:.0f}s", flush=True)
    store.delete(stale)

    count = store.count()
    print(f"collection {store.collection}: {count} rows ({embedder.device})")
    if count != len(passages):
        raise RuntimeError(f"Expected {len(passages)} rows, found {count}")


if __name__ == "__main__":
    main()
