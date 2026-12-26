"""Exercise the real TinyFish reader/transport against an HTTP fixture."""

import asyncio
import importlib
import json
import sys

import pytest

# The opt-in reader has its own installation; do not add its requirements to
# collection of LEANN's ordinary test suite.
httpx = pytest.importorskip("httpx")
reader = importlib.import_module("apps.tinyfish_data.tinyfish_reader")
export = importlib.import_module("apps.tinyfish_data.__main__")


def install_server(
    monkeypatch, rows, results=None, errors=None, status=200, error=None, fetch_status=200
):
    """Install an HTTP server fixture that observes every request the reader sends."""
    requests = []

    def handle(request):
        requests.append(request)
        assert request.headers["X-API-Key"] == "test-key"
        assert request.headers["X-TF-Client-Name"] == "LEANN"
        assert request.headers["User-Agent"] == reader.USER_AGENT
        assert "authorization" not in request.headers
        if request.url.host == "api.search.tinyfish.ai":
            assert request.method == "GET"
            if status != 200:
                return httpx.Response(status, json=error or {"detail": "nope"})
            return httpx.Response(200, json={"query": request.url.params["query"], "results": rows})
        assert str(request.url).rstrip("/") == reader.FETCH_URL
        payload = json.loads(request.content)
        assert payload["format"] == "markdown"
        assert payload["per_url_timeout_ms"] == reader.PER_URL_TIMEOUT_MS
        if fetch_status != 200:
            return httpx.Response(fetch_status, json=error)
        return httpx.Response(200, json={"results": results or [], "errors": errors or []})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests


def row(url, snippet="Search snippet", title="A source"):
    return {"url": url, "title": title, "snippet": snippet}


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", " test-key ")


def test_search_fetch_real_transport(monkeypatch, caplog):
    first = row("https://example.com/one")
    second = row("https://example.com/two", "Kept snippet")
    requests = install_server(
        monkeypatch,
        [
            first,
            first,
            {"title": "no url"},
            row("javascript:alert(1)"),
            second,
            row("https://x.io"),
        ],
        results=[
            {"url": first["url"], "title": "Page title", "text": "# Page\n\nText"},
            {"url": "https://unrequested.example/", "title": "Stray", "text": "Not asked for"},
        ],
        errors=[{"url": second["url"], "error": "bot_blocked"}],
    )
    documents = asyncio.run(reader.TinyFishReader().read_web_data("research web sources", 2, True))
    assert len(requests) == 2
    assert requests[0].url.params["query"] == "research web sources"
    assert json.loads(requests[1].content)["urls"] == [first["url"], second["url"]]
    assert documents[0] == {
        "text": "# Page\n\nText",
        "metadata": {"url": first["url"], "title": "Page title", "source": "tinyfish"},
    }
    assert documents[1]["text"] == "Kept snippet"
    assert documents[1]["metadata"]["title"] == "A source"
    assert "(bot_blocked); keeping its snippet" in caplog.text
    assert "unrequested" not in str(documents)


def test_search_only_skips_blank_snippets(monkeypatch):
    requests = install_server(
        monkeypatch,
        [row("https://example.com/empty", "  "), row("https://example.com", "Text", "")],
    )
    documents = asyncio.run(reader.TinyFishReader().read_web_data("sources"))
    assert len(requests) == 1
    assert documents == [
        {
            "text": "Text",
            "metadata": {
                "url": "https://example.com",
                "title": "https://example.com",
                "source": "tinyfish",
            },
        }
    ]


def test_failed_fetch_request_keeps_snippets(monkeypatch, caplog):
    error = {"error": {"code": "RATE_LIMITED", "message": "slow down"}}
    rows = [row("https://example.com/one", "First"), row("https://example.com/two")]
    requests = install_server(monkeypatch, rows, fetch_status=429, error=error)
    documents = asyncio.run(reader.TinyFishReader().read_web_data("sources", 2, True))
    assert len(requests) == 2
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "HTTP 429): slow down; keeping the search snippets" in caplog.text


def install_split(monkeypatch, fetch_handler):
    """Answer search normally and hand fetch requests to fetch_handler."""
    rows = [row("https://example.com/one", "First"), row("https://example.com/two")]
    calls = []

    async def handle(request):
        calls.append(request)
        if request.url.host == "api.search.tinyfish.ai":
            return httpx.Response(200, json={"results": rows})
        return await fetch_handler(request)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return calls


def test_fetch_transport_error_keeps_snippets_without_the_key(monkeypatch, caplog):
    async def refuse(request):
        raise httpx.ConnectError("connect failed test-key", request=request)

    install_split(monkeypatch, refuse)
    documents = asyncio.run(reader.TinyFishReader().read_web_data("sources", 2, True))
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "ConnectError; keeping the search snippets" in caplog.text
    assert "test-key" not in caplog.text


def test_slow_fetch_ends_before_the_deadline_and_keeps_snippets(monkeypatch, caplog):
    seen = {}

    async def stall(request):
        seen["per_url"] = json.loads(request.content)["per_url_timeout_ms"]
        await asyncio.sleep(30)

    install_split(monkeypatch, stall)
    documents = asyncio.run(reader.TinyFishReader(timeout=5).read_web_data("sources", 2, True))
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "timed out; keeping the search snippets" in caplog.text
    assert 1000 <= seen["per_url"] <= 2000


def test_a_page_answering_at_its_limit_arrives_in_time(monkeypatch):
    async def at_limit(request):
        payload = json.loads(request.content)
        await asyncio.sleep(payload["per_url_timeout_ms"] / 1000 + 0.1)
        page = {"url": payload["urls"][0], "title": "Full", "text": "Full page"}
        return httpx.Response(200, json={"results": [page], "errors": []})

    install_split(monkeypatch, at_limit)
    documents = asyncio.run(reader.TinyFishReader(timeout=5).read_web_data("sources", 2, True))
    assert [document["text"] for document in documents] == ["Full page", "Search snippet"]


def test_no_time_left_skips_the_fetch(monkeypatch, caplog):
    async def unexpected(request):
        raise AssertionError("fetch should not be sent")

    calls = install_split(monkeypatch, unexpected)
    monkeypatch.setattr(reader, "FETCH_MARGIN", 5.0)
    documents = asyncio.run(reader.TinyFishReader(timeout=2).read_web_data("sources", 2, True))
    assert len(calls) == 1
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "No time left to fetch" in caplog.text


def test_empty_search_does_not_fetch(monkeypatch):
    requests = install_server(monkeypatch, [])
    assert asyncio.run(reader.TinyFishReader().read_web_data("sources", fetch=True)) == []
    assert len(requests) == 1


def test_error_message_is_surfaced_without_the_key(monkeypatch):
    error = {"error": {"code": "UNAUTHORIZED", "message": "bad key test-key"}}
    install_server(monkeypatch, [], status=401, error=error)
    with pytest.raises(RuntimeError, match=r"HTTP 401\): bad key \[REDACTED\]"):
        asyncio.run(reader.TinyFishReader().read_web_data("sources"))


@pytest.mark.parametrize(
    "status,reason",
    [
        (401, "invalid API key"),
        (402, "no credits left"),
        (403, "request forbidden by the upstream"),
        (429, "rate limited"),
    ],
)
def test_search_errors_without_message(monkeypatch, status, reason):
    install_server(monkeypatch, [], status=status)
    with pytest.raises(RuntimeError, match=f"HTTP {status}\\): {reason}"):
        asyncio.run(reader.TinyFishReader().read_web_data("sources"))


@pytest.mark.parametrize("body", [{"rows": []}, {"results": {}}, []])
def test_invalid_search_payload_is_an_error(monkeypatch, body):
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    monkeypatch.setattr(
        reader.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    with pytest.raises(RuntimeError, match="invalid response|missing its results list"):
        asyncio.run(reader.TinyFishReader().read_web_data("sources"))


def test_a_redirect_is_not_followed(monkeypatch):
    seen = []

    def handle(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://elsewhere.example/"})

    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        reader.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    with pytest.raises(RuntimeError, match="HTTP 302"):
        asyncio.run(reader.TinyFishReader().read_web_data("sources"))
    assert seen == ["api.search.tinyfish.ai"]


def test_api_key_is_required_and_checked(monkeypatch):
    monkeypatch.delenv("TINYFISH_API_KEY")
    with pytest.raises(ValueError, match="TINYFISH_API_KEY"):
        reader.TinyFishReader()
    assert reader.TinyFishReader(api_key="explicit").api_key == "explicit"
    for bad in ("tf-live\nsecret", "tf live", "tf-\u200bkey"):
        with pytest.raises(ValueError) as caught:
            reader.TinyFishReader(api_key=bad)
        assert bad.strip() not in str(caught.value)


@pytest.mark.parametrize("query,limit", [("", 1), (" ", 1), ("x", 0), ("x", 11), ("x" * 2001, 1)])
def test_invalid_arguments(query, limit):
    with pytest.raises(ValueError):
        asyncio.run(reader.TinyFishReader().read_web_data(query, limit))


def test_overall_timeout(monkeypatch):
    async def stalled(*args):
        await asyncio.Event().wait()

    instance = reader.TinyFishReader(timeout=0.01)
    monkeypatch.setattr(instance, "_read", stalled)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(instance.read_web_data("sources"))


def test_export_command_preserves_sources(monkeypatch, tmp_path, capsys):
    async def read_data(self, query, limit, fetch):
        assert (query, limit, fetch, self.timeout) == ("web sources", 5, False, 150)
        return [
            {
                "text": "Useful café snippet",
                "metadata": {"url": "https://example.com/../../source", "title": "A source"},
            }
        ]

    monkeypatch.setattr(reader.TinyFishReader, "read_web_data", read_data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["tinyfish_data", "--search-query", "web sources", "--output-dir", str(tmp_path)],
    )
    export.main()
    paths = list(tmp_path.glob("*.md"))
    assert len(paths) == 1
    assert paths[0].name.startswith("example-com-source-")
    text = paths[0].read_text(encoding="utf-8")
    assert text.startswith("# A source\n\nSource: https://example.com/../../source\n")
    assert "Exported 1" in capsys.readouterr().out


def test_rag_app_chunks_web_documents_with_sources(monkeypatch):
    pytest.importorskip("leann")
    pytest.importorskip("llama_index.core")
    rag = importlib.import_module("apps.tinyfish_rag")

    async def read_data(self, query, limit, fetch):
        assert (query, limit, fetch) == ("web sources", 5, True)
        return [
            {
                "text": "LEANN recomputes embeddings. " * 40,
                "metadata": {"url": "https://a.io/x", "title": "A source", "source": "tinyfish"},
            }
        ]

    monkeypatch.setattr(reader.TinyFishReader, "read_web_data", read_data)
    app = rag.TinyFishWebRAG()
    args = app.parser.parse_args(["--search-query", "web sources", "--fetch"])
    texts = asyncio.run(app.load_data(args))
    assert texts
    assert texts[0]["text"].startswith("A source\nSource: https://a.io/x")
    assert all(text["metadata"]["url"] == "https://a.io/x" for text in texts)
