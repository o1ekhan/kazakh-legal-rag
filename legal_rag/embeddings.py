"""multilingual-e5 embeddings: GPU in half precision when available, otherwise CPU."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
# E5 is trained with these prefixes; retrieval quality drops without them.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        if self.device == "cuda":
            self.model.half()
        self.dimension = len(self.embed_query("test"))
        # Room for text after the prefix and the two special tokens.
        self.max_tokens = self.model.max_seq_length - 2 - self.count_tokens(PASSAGE_PREFIX)

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False, verbose=False))

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        batch_size = 32 if self.device == "cuda" else 16
        vectors = self.model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.astype("float32").tolist()

    def embed_query(self, question: str) -> list[float]:
        return self._encode([QUERY_PREFIX + question])[0]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([PASSAGE_PREFIX + text for text in texts])
