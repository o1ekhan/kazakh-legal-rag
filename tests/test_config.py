import pytest

from legal_rag.config import MilvusSettings


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr("legal_rag.config.load_dotenv", lambda: None)
    for name in ("MILVUS_URI", "MILVUS_TOKEN", "MILVUS_COLLECTION"):
        monkeypatch.delenv(name, raising=False)


def test_missing_settings_are_named(monkeypatch):
    monkeypatch.setenv("MILVUS_URI", "https://example.invalid")
    with pytest.raises(RuntimeError, match="MILVUS_TOKEN, MILVUS_COLLECTION"):
        MilvusSettings.from_env()


def test_secrets_are_not_in_repr(monkeypatch):
    monkeypatch.setenv("MILVUS_URI", "https://example.invalid")
    monkeypatch.setenv("MILVUS_TOKEN", "secret-token")
    monkeypatch.setenv("MILVUS_COLLECTION", "c")
    text = repr(MilvusSettings.from_env())
    assert "secret-token" not in text and "example.invalid" not in text
