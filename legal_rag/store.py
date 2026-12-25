"""The Zilliz Cloud / Milvus collection that holds the passages."""

from __future__ import annotations

from collections.abc import Sequence

from pymilvus import DataType, MilvusClient

from legal_rag.config import MilvusSettings
from legal_rag.passages import Passage

METADATA = {
    "chunk_id": 64,
    "code_key": 32,
    "code_name": 256,
    "code_language": 8,
    "chapter": 2048,
    "article_number": 16,
    "article_title": 2048,
    "paragraph_number": 16,
    "edition_date": 16,
    "source_url": 256,
}


class VectorStore:
    def __init__(self, settings: MilvusSettings, client: MilvusClient | None = None) -> None:
        self.collection = settings.collection
        self.client = client or MilvusClient(uri=settings.uri, token=settings.token, timeout=60)

    def ensure_collection(self, dimension: int) -> None:
        if self.client.has_collection(self.collection):
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=72)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dimension)
        schema.add_field("text", DataType.VARCHAR, max_length=16384)
        schema.add_field("part", DataType.INT16)
        schema.add_field("content_hash", DataType.VARCHAR, max_length=32)
        for name, length in METADATA.items():
            nullable = name == "paragraph_number"
            schema.add_field(name, DataType.VARCHAR, max_length=length, nullable=nullable)
        index = self.client.prepare_index_params()
        index.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
        self.client.create_collection(
            self.collection, schema=schema, index_params=index, consistency_level="Strong"
        )

    def hashes(self) -> dict[str, str]:
        iterator = self.client.query_iterator(
            self.collection, filter="", output_fields=["id", "content_hash"], batch_size=1000
        )
        found: dict[str, str] = {}
        try:
            while rows := iterator.next():
                found.update((row["id"], row["content_hash"]) for row in rows)
        finally:
            iterator.close()
        return found

    def upsert(self, passages: Sequence[Passage], vectors: Sequence[list[float]]) -> None:
        rows = [
            {
                "id": passage.id,
                "vector": vector,
                "text": passage.text,
                "part": passage.part,
                "content_hash": passage.content_hash,
                **{name: passage.chunk[name] for name in METADATA},
            }
            for passage, vector in zip(passages, vectors, strict=True)
        ]
        self.client.upsert(self.collection, rows)

    def delete(self, ids: Sequence[str]) -> None:
        for start in range(0, len(ids), 500):
            self.client.delete(self.collection, ids=list(ids[start : start + 500]))

    def count(self) -> int:
        rows = self.client.query(self.collection, filter="", output_fields=["count(*)"])
        return rows[0]["count(*)"]

    def search(self, vector: list[float], limit: int = 10, filter: str = "") -> list[dict]:
        hits = self.client.search(
            self.collection,
            data=[vector],
            limit=limit,
            filter=filter,
            output_fields=["text", "part", *METADATA],
        )[0]
        return [{**hit["entity"], "id": hit["id"], "score": hit["distance"]} for hit in hits]
