"""Exercise the real SpecStream reader/transport against an HTTP fixture."""

import asyncio
import importlib
import json
import sys

import pytest

# The opt-in reader has its own installation; do not add its requirements to
# collection of LEANN's ordinary test suite.
httpx = pytest.importorskip("httpx")
reader = importlib.import_module("apps.specstream_data.specstream_reader")
export = importlib.import_module("apps.specstream_data.__main__")


def install_server(monkeypatch, sources, results=None, status=200, error=None, extract_status=200):
    """Install an HTTP server fixture that observes every request the reader sends."""
    requests = []

    def handle(request):
        requests.append(request)
        assert request.headers["User-Agent"] == reader.USER_AGENT
        assert request.headers["Authorization"] == "Bearer test-key"
        assert "cookie" not in request.headers
        payload = json.loads(request.content)
        if str(request.url) == f"{reader.API_URL}/web-search":
            if status != 200:
                return httpx.Response(status, json=error or {"detail": "nope"})
            return httpx.Response(200, json={"data": {"query": payload["q"], "sources": sources}})
        assert str(request.url) == f"{reader.API_URL}/extract"
        assert payload["format"] == "markdown"
        if extract_status != 200:
            return httpx.Response(extract_status, json=error)
        return httpx.Response(200, json={"data": {"results": results or []}})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests


def source(url, snippet="Search snippet", title="A source", highlights=None):
    return {"url": url, "title": title, "snippet": snippet, "highlights": highlights or []}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("SPECSTREAM_API_KEY", " test-key ")


def test_search_extract_real_transport(monkeypatch, caplog):
    first = source("https://example.com/one")
    second = source("https://example.com/two", "Kept snippet")
    requests = install_server(
        monkeypatch,
        [first, first, {"title": "no url"}, second, source("https://example.com/three")],
        [
            {"url": first["url"], "status": "ok", "title": "Page title", "text": "# Page\n\nText"},
            {"url": second["url"], "status": "blocked", "reason": "robots", "text": ""},
        ],
    )
    documents = asyncio.run(
        reader.SpecStreamReader().read_web_data("research web sources", 2, True)
    )
    assert len(requests) == 2
    assert json.loads(requests[0].content) == {
        "q": "research web sources",
        "num": 2,
        "speed": "fast",
    }
    assert json.loads(requests[1].content)["urls"] == [first["url"], second["url"]]
    assert documents[0] == {
        "text": "# Page\n\nText",
        "metadata": {"url": first["url"], "title": "Page title", "source": "specstream"},
    }
    assert documents[1]["text"] == "Kept snippet"
    assert documents[1]["metadata"]["title"] == "A source"
    assert "(robots); keeping its snippet" in caplog.text


def test_search_only_highlights_and_blank_snippets(monkeypatch):
    requests = install_server(
        monkeypatch,
        [
            source("https://example.com/empty", "  "),
            source("https://example.com", " ", "", ["First.", "Second."]),
        ],
    )
    documents = asyncio.run(reader.SpecStreamReader(speed="default").read_web_data("sources"))
    assert len(requests) == 1
    assert json.loads(requests[0].content)["speed"] == "default"
    assert documents == [
        {
            "text": "First. Second.",
            "metadata": {
                "url": "https://example.com",
                "title": "https://example.com",
                "source": "specstream",
            },
        }
    ]


def test_failed_extract_request_keeps_snippets(monkeypatch, caplog):
    error = {"error": {"code": "rate_limited", "message": "slow down"}}
    sources = [source("https://example.com/one", "First"), source("https://example.com/two")]
    requests = install_server(monkeypatch, sources, extract_status=429, error=error)
    documents = asyncio.run(reader.SpecStreamReader().read_web_data("sources", 2, True))
    assert len(requests) == 2
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "HTTP 429): slow down; keeping the search snippets" in caplog.text


def test_empty_search_does_not_extract(monkeypatch):
    requests = install_server(monkeypatch, [])
    assert asyncio.run(reader.SpecStreamReader().read_web_data("sources", extract=True)) == []
    assert len(requests) == 1


def test_error_message_is_surfaced(monkeypatch):
    error = {"error": {"code": "invalid_params", "message": "q is too long"}}
    install_server(monkeypatch, [], status=422, error=error)
    with pytest.raises(RuntimeError, match=r"HTTP 422\): q is too long"):
        asyncio.run(reader.SpecStreamReader().read_web_data("sources"))


@pytest.mark.parametrize(
    "status,reason", [(401, "invalid API key"), (402, "out of credits"), (429, "rate limited")]
)
def test_search_errors_without_message(monkeypatch, status, reason):
    install_server(monkeypatch, [], status=status)
    with pytest.raises(RuntimeError, match=f"HTTP {status}\\): {reason}"):
        asyncio.run(reader.SpecStreamReader().read_web_data("sources"))


@pytest.mark.parametrize("body", [{"sources": []}, {"data": {"results": []}}, []])
def test_invalid_search_payload_is_an_error(monkeypatch, body):
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    monkeypatch.setattr(
        reader.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    with pytest.raises(RuntimeError, match="invalid response|missing its sources list"):
        asyncio.run(reader.SpecStreamReader().read_web_data("sources"))


def test_api_key_is_required(monkeypatch):
    monkeypatch.delenv("SPECSTREAM_API_KEY")
    with pytest.raises(ValueError, match="SPECSTREAM_API_KEY"):
        reader.SpecStreamReader()
    assert reader.SpecStreamReader(api_key="explicit").api_key == "explicit"


@pytest.mark.parametrize("query,limit", [("", 1), (" ", 1), ("x", 0), ("x", 21)])
def test_invalid_arguments(query, limit):
    with pytest.raises(ValueError):
        asyncio.run(reader.SpecStreamReader().read_web_data(query, limit))


def test_invalid_speed():
    with pytest.raises(ValueError, match="speed"):
        reader.SpecStreamReader(speed="slow")


def test_overall_timeout(monkeypatch):
    async def stalled(*args):
        await asyncio.Event().wait()

    instance = reader.SpecStreamReader(timeout=0.01)
    monkeypatch.setattr(instance, "_read", stalled)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(instance.read_web_data("sources"))


def test_export_command_preserves_sources(monkeypatch, tmp_path, capsys):
    async def read_data(self, query, limit, extract):
        assert (query, limit, extract, self.speed) == ("web sources", 5, False, "fast")
        return [
            {
                "text": "Useful café snippet",
                "metadata": {"url": "https://example.com/../../source", "title": "A source"},
            }
        ]

    monkeypatch.setattr(reader.SpecStreamReader, "read_web_data", read_data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["specstream_data", "--search-query", "web sources", "--output-dir", str(tmp_path)],
    )
    export.main()
    paths = list(tmp_path.glob("*.md"))
    assert len(paths) == 1
    assert paths[0].parent == tmp_path
    assert paths[0].name.startswith("example-com-source-")
    text = paths[0].read_text(encoding="utf-8")
    assert text.startswith("# A source\n\nSource: https://example.com/../../source\n")
    assert "Useful café snippet" in text
    assert "Exported 1" in capsys.readouterr().out


def test_rag_app_chunks_web_documents_with_sources(monkeypatch):
    pytest.importorskip("leann")
    pytest.importorskip("llama_index.core")
    rag = importlib.import_module("apps.specstream_rag")

    async def read_data(self, query, limit, extract):
        assert (query, limit, extract) == ("web sources", 5, True)
        return [
            {
                "text": "LEANN recomputes embeddings. " * 40,
                "metadata": {"url": "https://a.io/x", "title": "A source", "source": "specstream"},
            }
        ]

    monkeypatch.setattr(reader.SpecStreamReader, "read_web_data", read_data)
    app = rag.SpecStreamWebRAG()
    args = app.parser.parse_args(["--search-query", "web sources", "--extract"])
    texts = asyncio.run(app.load_data(args))
    # Not a chunk count: when nltk's tokenizer is unavailable (see docs/faq.md),
    # chunking falls back to one chunk per document.
    assert texts
    assert texts[0]["text"].startswith("A source\nSource: https://a.io/x")
    assert all(text["metadata"]["url"] == "https://a.io/x" for text in texts)
