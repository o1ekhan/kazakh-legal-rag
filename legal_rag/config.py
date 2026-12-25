"""Settings from .env; real environment variables take precedence."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass(frozen=True)
class MilvusSettings:
    uri: str = field(repr=False)
    token: str = field(repr=False)
    collection: str

    @classmethod
    def from_env(cls) -> MilvusSettings:
        load_dotenv()
        names = ("MILVUS_URI", "MILVUS_TOKEN", "MILVUS_COLLECTION")
        missing = [name for name in names if not os.getenv(name)]
        if missing:
            raise RuntimeError(f"Set {', '.join(missing)} in .env (see .env.example)")
        return cls(*(os.environ[name] for name in names))


@dataclass(frozen=True)
class LLMSettings:
    """Any provider with an OpenAI-compatible chat API."""

    api_key: str = field(repr=False)
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> LLMSettings:
        load_dotenv()
        missing = [name for name in ("LLM_API_KEY", "LLM_MODEL") if not os.getenv(name)]
        if missing:
            raise RuntimeError(f"Set {', '.join(missing)} in .env (see .env.example)")
        return cls(
            os.environ["LLM_API_KEY"],
            os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1",
            os.environ["LLM_MODEL"],
        )
