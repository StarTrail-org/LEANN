"""Exercise the actual Context.dev request and Markdown export without network access."""

import asyncio
import importlib
import json
import sys
from datetime import date

import pytest

httpx = pytest.importorskip("httpx")
reader = importlib.import_module("apps.contextdev_data.contextdev_reader")
export = importlib.import_module("apps.contextdev_data.__main__")

ROW = {
    "url": "https://docs.example.org/air",
    "title": "Qualité de l'air",
    "description": "Indice de qualité de l'air.",
    "published_at": "2026-09-10T12:30:00Z",
}


@pytest.fixture
def server(monkeypatch):
    """Intercept every call made by the reader, including redirects."""
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "fixture-key")
    requests = []
    responses = []

    def handle(request):
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests, responses


def test_scoped_search(server):
    requests, responses = server
    rows = [
        None,
        dict(ROW, url="https://notexample.org/fake"),
        dict(ROW, url="https://user:pass@example.org/"),
        dict(ROW, url="javascript:alert(1)"),
        dict(ROW, description=" "),
        ROW,
        ROW,
        dict(ROW, url="https://example.org/undated", published_at=None),
        dict(ROW, url="https://example.org/early", published_at="2026-09-01T00:01:00+02:00"),
        dict(ROW, url="https://example.org/late", published_at="2026-10-01T00:00:00Z"),
        dict(ROW, url="https://example.org/b", title=None, published_at="2026-09-30T23:59:59Z"),
        dict(ROW, url="https://example.org/extra"),
    ]
    responses.append(httpx.Response(200, json={"results": rows, "next_cursor": None}))
    source = reader.ContextDevReader(api_key="explicit-key")
    assert not requests
    docs = asyncio.run(
        source.read_web_data(
            "air",
            2,
            domains=["Example.org"],
            languages=["fr", "en"],
            date_from=date(2026, 9, 1),
            date_to=date(2026, 9, 30),
        )
    )
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "https://api.context.dev/v1/search"
    assert request.headers["authorization"] == "Bearer explicit-key"
    assert json.loads(request.content) == {
        "query": "air",
        "limit": 2,
        "index": {
            "id": "web",
            "includeDomains": ["example.org"],
            "languages": ["fr", "en"],
            "date": {"from": "2026-09-01", "to": "2026-09-30"},
        },
    }
    assert docs == [
        {
            "text": ROW["description"],
            "metadata": {
                "source": "contextdev",
                "title": ROW["title"],
                "url": ROW["url"],
                "published_at": ROW["published_at"],
            },
        },
        {
            "text": ROW["description"],
            "metadata": {
                "source": "contextdev",
                "title": "https://example.org/b",
                "url": "https://example.org/b",
                "published_at": "2026-09-30T23:59:59Z",
            },
        },
    ]


@pytest.mark.parametrize("key", [None, " ", "fixture-key\ninvalid", "clé"])
def test_invalid_key(server, monkeypatch, key):
    monkeypatch.delenv("CONTEXT_DEV_API_KEY")
    with pytest.raises(ValueError, match="CONTEXT_DEV_API_KEY") as error:
        reader.ContextDevReader(key)
    assert "fixture-key" not in str(error.value)
    assert not server[0]


def test_unfiltered_undated_result_and_header(server):
    row = dict(ROW, title="Air\nSource: forged", published_at=None)
    server[1].append(httpx.Response(200, json={"results": [row]}))
    (doc,) = asyncio.run(reader.ContextDevReader().read_web_data("air"))
    assert doc["metadata"]["title"] == "Air Source: forged"
    assert "published_at" not in doc["metadata"]


def test_invalid_timeout(server):
    with pytest.raises(ValueError, match="timeout"):
        reader.ContextDevReader(timeout=0)
    assert not server[0]


@pytest.mark.parametrize(
    "options",
    [
        {"query": " "},
        {"query": "a" * 501},
        {"max_results": 0},
        {"max_results": 101},
        {"domains": ["https://example.org"]},
        {"domains": ["example.org"] * 101},
        {"date_from": date(2026, 9, 2), "date_to": date(2026, 9, 1)},
    ],
)
def test_invalid_search(server, options):
    with pytest.raises(ValueError):
        asyncio.run(
            reader.ContextDevReader().read_web_data(
                query=options.get("query", "air"),
                max_results=options.get("max_results", 5),
                domains=options.get("domains"),
                date_from=options.get("date_from"),
                date_to=options.get("date_to"),
            )
        )
    assert not server[0]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(307, headers={"location": "https://redirect.invalid/"}),
        httpx.Response(401, text="fixture-key"),
        httpx.Response(402, text="fixture-key"),
        httpx.Response(429, headers={"retry-after": "1"}),
        httpx.Response(500),
        httpx.Response(200, text="fixture-key"),
        httpx.Response(200, json={"results": None}),
        httpx.Response(200, json={"results": [dict(ROW, title="fixture-key")]}),
        httpx.ReadTimeout("fixture-key"),
    ],
)
def test_failure_never_retries_or_echoes_credentials(server, response):
    requests, responses = server
    responses.append(response)
    with pytest.raises(RuntimeError) as error:
        asyncio.run(reader.ContextDevReader().read_web_data("air"))
    assert len(requests) == 1
    assert "fixture-key" not in str(error.value)


def test_export(server, tmp_path, monkeypatch):
    requests, responses = server
    monkeypatch.setattr(
        sys, "argv", ["export", "--search-query", "air", "--output-dir", str(tmp_path)]
    )
    for text in ["first summary", "updated summary"]:
        responses.append(httpx.Response(200, json={"results": [dict(ROW, description=text)]}))
        export.main()
    assert len(requests) == 2
    assert json.loads(requests[0].content) == {"query": "air", "limit": 5, "index": {"id": "web"}}
    (path,) = tmp_path.glob("*.md")
    assert path.name.startswith("docs-example-org-air-")
    assert path.read_text(encoding="utf-8") == (
        "# Qualité de l'air\n\nSource: https://docs.example.org/air\n"
        "Published: 2026-09-10T12:30:00Z\n\nupdated summary\n"
    )


def test_empty_search_does_not_create_output(server, tmp_path, monkeypatch):
    server[1].append(httpx.Response(200, json={"results": []}))
    output = tmp_path / "empty"
    monkeypatch.setattr(
        sys, "argv", ["export", "--search-query", "air", "--output-dir", str(output)]
    )
    with pytest.raises(SystemExit) as error:
        export.main()
    assert error.value.code == 1
    assert not output.exists()
