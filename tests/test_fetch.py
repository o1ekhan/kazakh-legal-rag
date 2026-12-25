import httpx
import pytest
from protego import Protego

from legal_rag.fetch import USER_AGENT, AccessDenied, PoliteFetcher
from legal_rag.sources import BASE_URL

ROBOTS = """
User-agent: *
Disallow: /api/
Allow: /api/documents/by-ngr/
Allow: /api/documents/*/versions
Allow: /api/documents/*$
Disallow: /api/documents/search
Disallow: /api/documents/*/content
Disallow: /search
Allow: /
"""
ALLOWED = f"{BASE_URL}/api/documents/by-ngr/K1?language=kaz"


def make_fetcher(status=200, body='{"document": {}}'):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS)
        return httpx.Response(status, text=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return PoliteFetcher(client=client, delay_seconds=0), calls


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("/api/documents/by-ngr/K1?language=kaz", True),
        ("/api/documents/abc/content", False),
        ("/api/documents/search?q=x", False),
        ("/search", False),
        ("/api/users", False),
    ],
)
def test_longest_robots_rule_wins(path, allowed):
    assert Protego.parse(ROBOTS).can_fetch(BASE_URL + path, USER_AGENT) is allowed


def test_second_fetch_uses_cache(tmp_path):
    fetcher, calls = make_fetcher()
    cache = tmp_path / "doc.json"
    assert fetcher.fetch_json(ALLOWED, cache) == {"document": {}}
    assert fetcher.fetch_json(ALLOWED, cache) == {"document": {}}
    assert calls == ["/robots.txt", "/api/documents/by-ngr/K1"]


def test_forbidden_url_is_never_requested(tmp_path):
    fetcher, calls = make_fetcher()
    with pytest.raises(AccessDenied, match="robots"):
        fetcher.fetch_json(f"{BASE_URL}/api/documents/abc/content", tmp_path / "x.json")
    assert calls == ["/robots.txt"]


@pytest.mark.parametrize("status", [302, 403, 429, 503])
def test_refusal_stops_without_retry_or_cache(tmp_path, status):
    fetcher, calls = make_fetcher(status=status)
    with pytest.raises(AccessDenied, match=str(status)):
        fetcher.fetch_json(ALLOWED, tmp_path / "x.json")
    assert len(calls) == 2
    assert not (tmp_path / "x.json").exists()


def test_html_challenge_is_not_cached(tmp_path):
    fetcher, _ = make_fetcher(body="<html>challenge</html>")
    with pytest.raises(AccessDenied, match="JSON"):
        fetcher.fetch_json(ALLOWED, tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()
