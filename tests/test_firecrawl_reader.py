"""Exercise the real Firecrawl reader/transport against an HTTP fixture."""

import asyncio
import importlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The opt-in reader has its own installation; do not add its requirements to
# collection of LEANN's ordinary test suite.
httpx = pytest.importorskip("httpx")
reader = importlib.import_module("apps.firecrawl_data.firecrawl_reader")
export = importlib.import_module("apps.firecrawl_data.__main__")


def install_server(monkeypatch, web_results, status=200, error=None, success=True):
    """Install an HTTP server fixture that observes every request the reader sends."""
    requests = []

    def handle(request):
        requests.append(request)
        assert str(request.url) == f"{reader.API_URL}/search"
        assert request.headers["User-Agent"] == reader.USER_AGENT
        assert request.headers["Authorization"] == "Bearer test-key"
        assert "cookie" not in request.headers
        if status != 200:
            return httpx.Response(status, json=error or {"detail": "nope"})
        if not success:
            return httpx.Response(200, json=error or {"success": False, "error": "search failed"})
        return httpx.Response(200, json={"success": True, "data": {"web": web_results}})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        reader.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(handle), **kwargs),
    )
    return requests


def result(url, description="Search snippet", title="A source", markdown=None, metadata=None):
    item = {"url": url, "title": title, "description": description}
    if markdown is not None:
        item["markdown"] = markdown
    if metadata is not None:
        item["metadata"] = metadata
    return item


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", " test-key ")


def test_search_scrape_real_transport(monkeypatch, caplog):
    first = result(
        "https://example.com/one",
        markdown="# Page\n\nScraped text",
        metadata={"title": "Page title", "statusCode": 200},
    )
    second = result(
        "https://example.com/two",
        description="Kept snippet",
        markdown="",
        metadata={"statusCode": 403, "error": "blocked"},
    )
    requests = install_server(
        monkeypatch,
        [first, first, {"title": "no url"}, second, result("https://example.com/three")],
    )
    documents = asyncio.run(reader.FirecrawlReader().read_web_data("research web sources", 2, True))
    assert len(requests) == 1
    assert json.loads(requests[0].content) == {
        "query": "research web sources",
        "limit": 2,
        "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True},
    }
    assert documents[0] == {
        "text": "# Page\n\nScraped text",
        "metadata": {"url": first["url"], "title": "Page title", "source": "firecrawl"},
    }
    assert documents[1] == {
        "text": "Kept snippet",
        "metadata": {"url": second["url"], "title": "A source", "source": "firecrawl"},
    }
    assert "(blocked); keeping its snippet" in caplog.text


def test_search_only_and_blank_snippets(monkeypatch):
    requests = install_server(
        monkeypatch,
        [
            result("https://example.com/empty", "  "),
            result("https://example.com", "Useful description", title=""),
        ],
    )
    documents = asyncio.run(reader.FirecrawlReader().read_web_data("web sources"))
    assert len(requests) == 1
    assert json.loads(requests[0].content) == {"query": "web sources", "limit": 5}
    assert documents == [
        {
            "text": "Useful description",
            "metadata": {
                "url": "https://example.com",
                "title": "https://example.com",
                "source": "firecrawl",
            },
        }
    ]


def test_empty_search_returns_empty_list(monkeypatch):
    requests = install_server(monkeypatch, [])
    assert asyncio.run(reader.FirecrawlReader().read_web_data("sources", scrape=True)) == []
    assert len(requests) == 1


def test_error_message_is_surfaced(monkeypatch):
    install_server(
        monkeypatch, [], status=422, error={"success": False, "error": "query is too long"}
    )
    with pytest.raises(RuntimeError, match=r"HTTP 422\): query is too long"):
        asyncio.run(reader.FirecrawlReader().read_web_data("sources"))


def test_success_false_payload_is_an_error(monkeypatch):
    install_server(
        monkeypatch, [], success=False, error={"success": False, "error": "Request timed out"}
    )
    with pytest.raises(RuntimeError, match="Request timed out"):
        asyncio.run(reader.FirecrawlReader().read_web_data("sources"))


@pytest.mark.parametrize(
    "status,reason", [(401, "invalid API key"), (402, "out of credits"), (429, "rate limited")]
)
def test_search_errors_without_message(monkeypatch, status, reason):
    install_server(monkeypatch, [], status=status)
    with pytest.raises(RuntimeError, match=f"HTTP {status}\\): {reason}"):
        asyncio.run(reader.FirecrawlReader().read_web_data("sources"))


@pytest.mark.parametrize("body", [{"web": []}, {"data": {"results": []}}, []])
def test_invalid_search_payload_is_an_error(monkeypatch, body):
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    monkeypatch.setattr(
        reader.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs)
    )
    with pytest.raises(RuntimeError, match="invalid response|missing its web list"):
        asyncio.run(reader.FirecrawlReader().read_web_data("sources"))


def test_api_key_is_required(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY")
    with pytest.raises(ValueError, match="FIRECRAWL_API_KEY"):
        reader.FirecrawlReader()
    assert reader.FirecrawlReader(api_key="explicit").api_key == "explicit"


@pytest.mark.parametrize("query,limit", [("", 1), (" ", 1), ("x", 0), ("x", 21)])
def test_invalid_arguments(query, limit):
    with pytest.raises(ValueError):
        asyncio.run(reader.FirecrawlReader().read_web_data(query, limit))


def test_invalid_timeout():
    with pytest.raises(ValueError, match="timeout"):
        reader.FirecrawlReader(timeout=0)


def test_overall_timeout(monkeypatch):
    async def stalled(*args):
        await asyncio.Event().wait()

    instance = reader.FirecrawlReader(timeout=0.01)
    monkeypatch.setattr(instance, "_read", stalled)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(instance.read_web_data("sources"))


def test_export_command_preserves_sources(monkeypatch, tmp_path, capsys):
    async def read_data(self, query, limit, scrape):
        assert (query, limit, scrape) == ("web sources", 5, False)
        return [
            {
                "text": "Useful café snippet",
                "metadata": {"url": "https://example.com/../../source", "title": "A source"},
            }
        ]

    monkeypatch.setattr(reader.FirecrawlReader, "read_web_data", read_data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["firecrawl_data", "--search-query", "web sources", "--output-dir", str(tmp_path)],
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


def test_export_command_exits_when_empty(monkeypatch, tmp_path):
    async def read_data(self, query, limit, scrape):
        return []

    monkeypatch.setattr(reader.FirecrawlReader, "read_web_data", read_data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["firecrawl_data", "--search-query", "web sources", "--output-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        export.main()
    assert exc.value.code == 1
    assert list(tmp_path.glob("*.md")) == []


def test_rag_app_chunks_web_documents_with_sources(monkeypatch):
    pytest.importorskip("leann")
    pytest.importorskip("llama_index.core")
    rag = importlib.import_module("apps.firecrawl_rag")

    async def read_data(self, query, limit, scrape):
        assert (query, limit, scrape) == ("web sources", 5, True)
        return [
            {
                "text": "LEANN recomputes embeddings. " * 40,
                "metadata": {"url": "https://a.io/x", "title": "A source", "source": "firecrawl"},
            }
        ]

    monkeypatch.setattr(reader.FirecrawlReader, "read_web_data", read_data)
    app = rag.FirecrawlWebRAG()
    args = app.parser.parse_args(["--search-query", "web sources", "--scrape"])
    texts = asyncio.run(app.load_data(args))
    # Not a chunk count: when nltk's tokenizer is unavailable (see docs/faq.md),
    # chunking falls back to one chunk per document.
    assert texts
    assert texts[0]["text"].startswith("A source\nSource: https://a.io/x")
    assert all(text["metadata"]["url"] == "https://a.io/x" for text in texts)
