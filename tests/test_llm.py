from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError

from legal_rag.config import LLMSettings
from legal_rag.llm import ChatModel


def make(monkeypatch, message, barrier=None):
    """A model whose API rejects a request with a temperature, giving `message` as the reason."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "temperature" in kwargs and message:
            if barrier:
                barrier.wait(timeout=5)
            response = httpx.Response(400, request=httpx.Request("POST", "https://llm.test"))
            raise BadRequestError(message, response=response, body=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" да "))])

    model = ChatModel(LLMSettings("key", "https://llm.test", "model"))
    monkeypatch.setattr(model.client.chat.completions, "create", create)
    return model, calls


def test_temperature_is_zero_when_supported(monkeypatch):
    model, calls = make(monkeypatch, None)
    assert model.complete("s", "u") == "да"
    assert calls[0]["temperature"] == 0


def test_temperature_is_dropped_once_when_rejected(monkeypatch):
    model, calls = make(monkeypatch, "'temperature' does not support 0 with this model")
    assert model.complete("s", "u") == model.complete("s", "u") == "да"
    assert ["temperature" in call for call in calls] == [True, False, False]


def test_parallel_requests_all_recover_from_the_rejection(monkeypatch):
    model, calls = make(monkeypatch, "'temperature' does not support 0", Barrier(4))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: model.complete("s", "u"), range(4))) == ["да"] * 4
    assert len(calls) == 8


def test_other_bad_requests_are_raised(monkeypatch):
    model, calls = make(monkeypatch, "context too long")
    with pytest.raises(BadRequestError):
        model.complete("s", "u")
    assert len(calls) == 1
