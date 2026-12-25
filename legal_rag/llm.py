"""Chat completion through any OpenAI-compatible provider."""

from __future__ import annotations

from openai import OpenAI

from legal_rag.config import LLMSettings


class ChatModel:
    def __init__(self, settings: LLMSettings) -> None:
        self.model = settings.model
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=60)

    def complete(self, system: str, user: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (response.choices[0].message.content or "").strip()
