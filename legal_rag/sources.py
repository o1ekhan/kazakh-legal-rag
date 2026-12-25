"""The legal acts that make up the corpus, addressed by their Adilet NGR id."""

from __future__ import annotations

from dataclasses import dataclass

BASE_URL = "https://adilet.zan.kz"
LANGUAGES = ("ru", "kk")
# Adilet uses its own language codes in the API and in page URLs.
API_LANGUAGE = {"ru": "rus", "kk": "kaz"}


@dataclass(frozen=True)
class Source:
    key: str
    ngr: str
    names: dict[str, str]

    def api_url(self, language: str) -> str:
        return f"{BASE_URL}/api/documents/by-ngr/{self.ngr}?language={API_LANGUAGE[language]}"

    def page_url(self, language: str) -> str:
        return f"{BASE_URL}/{API_LANGUAGE[language]}/docs/{self.ngr}"


SOURCES = (
    Source(
        "labour",
        "K1500000414",
        {"ru": "Трудовой кодекс РК", "kk": "ҚР Еңбек кодексі"},
    ),
    Source(
        "tax",
        "K2500000214",
        {"ru": "Налоговый кодекс РК", "kk": "ҚР Салық кодексі"},
    ),
    Source(
        "civil_general",
        "K940001000_",
        {
            "ru": "Гражданский кодекс РК (Общая часть)",
            "kk": "ҚР Азаматтық кодексі (Жалпы бөлім)",
        },
    ),
)
