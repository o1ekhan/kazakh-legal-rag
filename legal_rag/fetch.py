"""Polite, cached access to adilet.zan.kz.

Every URL is checked against the live robots.txt, requests are spaced out, and a
response that is already on disk is never requested again. Any refusal by the
server stops the run: there are no retries and no workarounds.
"""

from __future__ import annotations

import argparse
import json
import ssl
import time
from pathlib import Path

import httpx
import truststore
from protego import Protego

from legal_rag.sources import API_LANGUAGE, BASE_URL, LANGUAGES, SOURCES

USER_AGENT = "legal-rag-research/0.1"
RAW_DIR = Path("data/raw")
DELAY_SECONDS = 5.0


class AccessDenied(RuntimeError):
    """The site does not permit, or did not answer, the request."""


class PoliteFetcher:
    def __init__(
        self,
        client: httpx.Client | None = None,
        delay_seconds: float = DELAY_SECONDS,
    ) -> None:
        # The site's CA is known to the operating system but missing from certifi.
        self.client = client or httpx.Client(
            timeout=60.0,
            headers={"User-Agent": USER_AGENT},
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )
        self.delay_seconds = delay_seconds
        self._last_request: float | None = None
        self._robots: Protego | None = None

    def _get(self, url: str) -> httpx.Response:
        if self._last_request is not None:
            wait = self.delay_seconds - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
        try:
            response = self.client.get(url)
        finally:
            self._last_request = time.monotonic()
        # Redirects are not followed: the target would bypass the robots check.
        if response.status_code != 200:
            raise AccessDenied(f"HTTP {response.status_code} for {url}")
        return response

    def fetch_json(self, url: str, cache_path: Path) -> dict:
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        if self._robots is None:
            self._robots = Protego.parse(self._get(f"{BASE_URL}/robots.txt").text)
        if not self._robots.can_fetch(url, USER_AGENT):
            raise AccessDenied(f"robots.txt forbids {url}")
        response = self._get(url)
        try:
            payload = response.json()
        except ValueError as error:
            raise AccessDenied(f"Expected JSON from {url}") from error
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(response.text, encoding="utf-8")
        return payload


def load_document(fetcher: PoliteFetcher, source, language: str, raw_dir: Path = RAW_DIR) -> dict:
    payload = fetcher.fetch_json(
        source.api_url(language), raw_dir / f"{source.key}_{language}.json"
    )
    document = payload["document"]
    if document["group_number"] != source.ngr or document["language"] != API_LANGUAGE[language]:
        raise ValueError(
            f"Unexpected document for {source.key}/{language}: "
            f"{document['group_number']} in {document['language']}"
        )
    return document


def main() -> None:
    argparse.ArgumentParser(description="Download the source acts into data/raw").parse_args()
    fetcher = PoliteFetcher()
    for source in SOURCES:
        for language in LANGUAGES:
            document = load_document(fetcher, source, language)
            print(source.key, language, len(document["text_content"]), "chars", document["end_date"])


if __name__ == "__main__":
    main()
