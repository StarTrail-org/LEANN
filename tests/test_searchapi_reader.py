"""Exercise the real SearchApi reader/transport against an HTTP fixture."""

import asyncio
import importlib
import json
import sys

import pytest

# The opt-in reader has its own installation; do not add its requirements to
# collection of LEANN's ordinary test suite.
httpx = pytest.importorskip("httpx")
reader = importlib.import_module("apps.searchapi_data.searchapi_reader")
export = importlib.import_module("apps.searchapi_data.__main__")

GOTO = "https://www.google.com/goto?url=opaque"
FAVICON = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"


def row(link, snippet="Search snippet", title="A source", **extra):
    base = {"position": 1, "title": title, "link": link, "snippet": snippet, "favicon": FAVICON}
    base.update(extra)
    return base


def install_server(monkeypatch, body, status=200, resolve=None, resolve_status=200):
    """Install an HTTP server fixture that observes every request the reader sends."""
    requests = []
    rounds = iter(resolve or [])

    def handle(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.headers["User-Agent"] == reader.USER_AGENT
        assert request.url.host == "www.searchapi.io"
        assert request.url.path == "/api/v1/search"
        if request.url.params["engine"] == "google":
            assert request.method == "GET"
            assert "num" not in request.url.params
            if status != 200:
                return httpx.Response(status, json=body)
            return httpx.Response(200, json=body)
        assert request.url.params["engine"] == "google_resolve"
        assert request.method == "POST"
        payload = json.loads(request.content)
        assert 1 <= len(payload["results"]) <= reader.RESOLVE_BATCH
        assert all(set(item) == {"link_token", "id"} for item in payload["results"])
        if resolve_status != 200:
            return httpx.Response(resolve_status, json={"error": "Resolve is down."})
        return httpx.Response(200, json=next(rounds))

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests


def search_body(rows, **extra):
    body = {"search_metadata": {"status": "Success"}, "organic_results": rows}
    body.update(extra)
    return body


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", " test-key ")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(reader, "_sleep", fake_sleep)
    return waits


def test_search_real_transport_maps_results_and_resolves_redirects(monkeypatch, no_sleep):
    first = row("https://example.com/one", date="Dec 1, 2026", domain="example.com")
    redirect = row(GOTO, "Redirected snippet", "", domain="publisher.org", link_token="tok-1")
    rows = [
        first,
        first,
        {"title": "no link", "snippet": "x"},
        row("javascript:alert(1)"),
        redirect,
        row("https://x.io", "Too many"),
    ]
    resolve_rounds = [
        {
            "retry_after": 3,
            "results": [
                {"id": "0", "link_token": "tok-1"},  # not ready yet
                {"id": "stray", "link": "https://unrequested.example/"},
            ],
        },
        {"results": [{"id": "0", "link": "https://publisher.org/article"}]},
    ]
    requests = install_server(monkeypatch, search_body(rows), resolve=resolve_rounds)
    documents = asyncio.run(reader.SearchApiReader().read_web_data("research web sources", 2))
    assert len(requests) == 3
    assert requests[0].url.params["q"] == "research web sources"
    assert "time_period" not in requests[0].url.params
    assert json.loads(requests[1].content) == {"results": [{"link_token": "tok-1", "id": "0"}]}
    assert no_sleep == [3]
    assert documents == [
        {
            "text": "Search snippet",
            "metadata": {
                "url": "https://example.com/one",
                "title": "A source",
                "source": "searchapi",
                "domain": "example.com",
                "date": "Dec 1, 2026",
            },
        },
        {
            "text": "Redirected snippet",
            "metadata": {
                "url": "https://publisher.org/article",
                "title": "https://publisher.org/article",
                "source": "searchapi",
                "domain": "publisher.org",
            },
        },
    ]
    assert "unrequested" not in str(documents)


def test_base64_images_never_reach_the_documents(monkeypatch, tmp_path):
    rows = [
        row("https://example.com", thumbnail=FAVICON, source={"icon": FAVICON}),
        row("https://example.com/b", "Blank title", "", image=FAVICON),
    ]
    body = search_body(rows, top_stories=[{"thumbnail": FAVICON}], ads=[{"favicon": FAVICON}])
    install_server(monkeypatch, body)
    documents = asyncio.run(
        reader.SearchApiReader().read_web_data("sources", resolve_redirects=False)
    )
    assert len(documents) == 2
    rendered = json.dumps(documents)
    paths = export.write_documents(documents, tmp_path)
    files = "".join(path.read_text(encoding="utf-8") for path in paths)
    for text in (rendered, files):
        assert "data:image" not in text
        assert "base64" not in text
        assert "favicon" not in text
        assert "thumbnail" not in text


@pytest.mark.parametrize(
    "body",
    [
        {"search_metadata": {"status": "Error"}, "error": reader.NO_RESULTS},
        {"search_metadata": {"status": "Success"}},
    ],
)
def test_a_page_with_no_results_is_empty_not_an_error(monkeypatch, body):
    requests = install_server(monkeypatch, body)
    assert asyncio.run(reader.SearchApiReader().read_web_data("sources")) == []
    assert len(requests) == 1


def test_another_error_on_a_200_is_a_failure(monkeypatch):
    body = {"search_metadata": {"status": "Error"}, "error": "Engine is unavailable test-key"}
    install_server(monkeypatch, body)
    with pytest.raises(RuntimeError, match=r"search failed: Engine is unavailable \[REDACTED\]"):
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))


def test_rejected_key_names_the_status_without_the_key(monkeypatch):
    install_server(monkeypatch, {"error": "Invalid API key."}, status=401)
    with pytest.raises(RuntimeError, match=r"HTTP 401\): Invalid API key\.") as caught:
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert "test-key" not in str(caught.value)


def test_error_text_is_redacted(monkeypatch):
    install_server(monkeypatch, {"error": "Bearer test-key is malformed"}, status=400)
    with pytest.raises(RuntimeError, match=r"HTTP 400\): Bearer \[REDACTED\] is malformed"):
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))


@pytest.mark.parametrize(
    "status,reason",
    [(401, "invalid API key"), (402, "no credits left"), (429, "rate limited")],
)
def test_search_errors_without_message(monkeypatch, status, reason):
    install_server(monkeypatch, {"detail": "nope"}, status=status)
    with pytest.raises(RuntimeError, match=f"HTTP {status}\\): {reason}"):
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))


@pytest.mark.parametrize("body", [{"organic_results": {}}, {"rows": []}, []])
def test_invalid_search_payload_is_an_error(monkeypatch, body):
    install_server(monkeypatch, body)
    with pytest.raises(RuntimeError, match="invalid response|missing its organic results"):
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))


def test_time_period_is_sent_and_checked(monkeypatch):
    requests = install_server(monkeypatch, search_body([row("https://example.com")]))
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources", 3, "last_week"))
    assert requests[0].url.params["time_period"] == "last_week"
    assert len(documents) == 1
    with pytest.raises(ValueError, match="time_period"):
        asyncio.run(reader.SearchApiReader().read_web_data("sources", 3, "tbs"))


def test_redirects_are_kept_when_resolving_is_off(monkeypatch):
    rows = [row(GOTO, domain="publisher.org", link_token="tok-1")]
    requests = install_server(monkeypatch, search_body(rows))
    documents = asyncio.run(
        reader.SearchApiReader().read_web_data("sources", resolve_redirects=False)
    )
    assert len(requests) == 1
    assert documents[0]["metadata"] == {
        "url": GOTO,
        "title": "A source",
        "source": "searchapi",
        "domain": "publisher.org",
        "url_is_redirect": True,
    }


def test_a_redirect_that_never_resolves_keeps_its_link(monkeypatch, no_sleep, caplog):
    rows = [row(GOTO, link_token="tok-1"), row(GOTO + "&b=2", link_token="tok-2")]
    resolve_rounds = [
        {
            "retry_after": 2,
            "results": [
                {"id": "0", "link_token": "tok-1", "error": "Could not resolve."},
                {"id": "1", "link_token": "tok-2"},
            ],
        },
        {"retry_after": 2, "results": [{"id": "1", "link_token": "tok-2"}]},
        {"retry_after": 2, "results": [{"id": "1", "link_token": "tok-2"}]},
    ]
    requests = install_server(monkeypatch, search_body(rows), resolve=resolve_rounds)
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    # The failed token leaves after the first round; the pending one gets two idle rounds.
    assert len(requests) == 3
    assert json.loads(requests[2].content)["results"] == [{"link_token": "tok-2", "id": "1"}]
    assert no_sleep == [2]
    assert [document["metadata"]["url"] for document in documents] == [GOTO, GOTO + "&b=2"]
    assert all(document["metadata"]["url_is_redirect"] for document in documents)
    assert "1 redirects stayed unresolved" in caplog.text


def test_a_failed_resolve_keeps_the_rows(monkeypatch, caplog):
    rows = [row(GOTO, link_token="tok-1"), row("https://example.com/plain")]
    requests = install_server(monkeypatch, search_body(rows), resolve_status=429)
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert len(requests) == 2
    assert [document["metadata"]["url"] for document in documents] == [
        GOTO,
        "https://example.com/plain",
    ]
    assert "HTTP 429): Resolve is down.; keeping the Google links" in caplog.text


def install_split(monkeypatch, resolve_handler):
    """Answer the search normally and hand resolve requests to resolve_handler."""
    rows = [row(GOTO, "First", link_token="tok-1"), row("https://example.com/two")]
    calls = []

    async def handle(request):
        calls.append(request)
        if request.url.params["engine"] == "google":
            return httpx.Response(200, json=search_body(rows))
        return await resolve_handler(request)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return calls


def test_resolve_transport_error_keeps_rows_without_the_key(monkeypatch, caplog):
    async def refuse(request):
        raise httpx.ConnectError("connect failed test-key", request=request)

    install_split(monkeypatch, refuse)
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "ConnectError; keeping the Google links" in caplog.text
    assert "test-key" not in caplog.text


def test_slow_resolve_ends_before_the_deadline_and_keeps_rows(monkeypatch, caplog):
    async def stall(request):
        await asyncio.sleep(30)

    install_split(monkeypatch, stall)
    documents = asyncio.run(reader.SearchApiReader(timeout=3).read_web_data("sources"))
    assert [document["metadata"]["url"] for document in documents] == [
        GOTO,
        "https://example.com/two",
    ]
    assert "timed out; keeping the Google links" in caplog.text


def test_no_time_left_skips_the_resolve(monkeypatch, caplog):
    async def unexpected(request):
        raise AssertionError("resolve should not be sent")

    calls = install_split(monkeypatch, unexpected)
    monkeypatch.setattr(reader, "RESOLVE_MARGIN", 5.0)
    documents = asyncio.run(reader.SearchApiReader(timeout=2).read_web_data("sources"))
    assert len(calls) == 1
    assert [document["text"] for document in documents] == ["First", "Search snippet"]
    assert "No time left to resolve" in caplog.text


def test_a_retry_that_would_pass_the_budget_stops(monkeypatch, no_sleep):
    rows = [row(GOTO, link_token="tok-1")]
    resolve_rounds = [{"retry_after": 100, "results": [{"id": "0", "link_token": "tok-1"}]}]
    requests = install_server(monkeypatch, search_body(rows), resolve=resolve_rounds)
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert len(requests) == 2
    assert no_sleep == []
    assert documents[0]["metadata"]["url"] == GOTO


def test_blank_snippets_are_skipped(monkeypatch):
    rows = [row("https://example.com/empty", "  "), row("https://example.com", "Text", "")]
    install_server(monkeypatch, search_body(rows))
    documents = asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert documents == [
        {
            "text": "Text",
            "metadata": {
                "url": "https://example.com",
                "title": "https://example.com",
                "source": "searchapi",
            },
        }
    ]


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
        asyncio.run(reader.SearchApiReader().read_web_data("sources"))
    assert seen == ["www.searchapi.io"]


def test_api_key_is_required_and_checked(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY")
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY"):
        reader.SearchApiReader()
    assert reader.SearchApiReader(api_key="explicit").api_key == "explicit"
    for bad in ("sk-live\nsecret", "sk live", "sk-​key"):
        with pytest.raises(ValueError) as caught:
            reader.SearchApiReader(api_key=bad)
        assert bad.strip() not in str(caught.value)


@pytest.mark.parametrize("query,limit", [("", 1), (" ", 1), ("x", 0), ("x", 11), ("x" * 2001, 1)])
def test_invalid_arguments(query, limit):
    with pytest.raises(ValueError):
        asyncio.run(reader.SearchApiReader().read_web_data(query, limit))


def test_overall_timeout(monkeypatch):
    async def stalled(*args):
        await asyncio.Event().wait()

    instance = reader.SearchApiReader(timeout=0.01)
    monkeypatch.setattr(instance, "_read", stalled)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(instance.read_web_data("sources"))


def test_export_command_preserves_sources(monkeypatch, tmp_path, capsys):
    async def read_data(self, query, limit, time_period, resolve):
        assert (query, limit, time_period, resolve, self.timeout) == (
            "web sources",
            5,
            "last_month",
            False,
            150,
        )
        return [
            {
                "text": "Useful café snippet",
                "metadata": {
                    "url": "https://example.com/../../source",
                    "title": "A source",
                    "domain": "example.com",
                    "date": "Dec 1, 2026",
                },
            }
        ]

    monkeypatch.setattr(reader.SearchApiReader, "read_web_data", read_data)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "searchapi_data",
            "--search-query",
            "web sources",
            "--time-period",
            "last_month",
            "--no-resolve-redirects",
            "--output-dir",
            str(tmp_path),
        ],
    )
    export.main()
    paths = list(tmp_path.glob("*.md"))
    assert len(paths) == 1
    assert paths[0].name.startswith("example-com-source-")
    text = paths[0].read_text(encoding="utf-8")
    assert text.startswith(
        "# A source\n\nSource: https://example.com/../../source\n"
        "Publisher: example.com\nDate: Dec 1, 2026\n\nUseful café snippet\n"
    )
    assert "Exported 1" in capsys.readouterr().out


def test_rag_app_chunks_web_documents_with_sources(monkeypatch):
    pytest.importorskip("leann")
    pytest.importorskip("llama_index.core")
    rag = importlib.import_module("apps.searchapi_rag")

    async def read_data(self, query, limit, time_period, resolve):
        assert (query, limit, time_period, resolve) == ("web sources", 5, None, True)
        return [
            {
                "text": "LEANN recomputes embeddings. " * 40,
                "metadata": {"url": "https://a.io/x", "title": "A source", "source": "searchapi"},
            }
        ]

    monkeypatch.setattr(reader.SearchApiReader, "read_web_data", read_data)
    app = rag.SearchApiWebRAG()
    args = app.parser.parse_args(["--search-query", "web sources"])
    texts = asyncio.run(app.load_data(args))
    assert texts
    assert texts[0]["text"].startswith("A source\nSource: https://a.io/x")
    assert all(text["metadata"]["url"] == "https://a.io/x" for text in texts)
