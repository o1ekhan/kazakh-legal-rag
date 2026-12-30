"""Chat completion through any OpenAI-compatible provider."""

from __future__ import annotations

from openai import BadRequestError, OpenAI

from legal_rag.config import LLMSettings


class ChatModel:
    def __init__(self, settings: LLMSettings) -> None:
        self.model = settings.model
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=60)
        self.options: dict = {"temperature": 0}

    def complete(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        options = self.options  # another thread may replace it during the request
        try:
            response = self._create(messages, options)
        except BadRequestError as error:
            # Some reasoning models only work with their default temperature.
            if "temperature" not in str(error) or not options:
                raise
            self.options = {}
            response = self._create(messages, {})
        return (response.choices[0].message.content or "").strip()

    def _create(self, messages: list[dict], options: dict):
        return self.client.chat.completions.create(
            model=self.model, messages=messages, **options
        )
