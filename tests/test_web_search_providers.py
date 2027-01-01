"""Offline unit tests for WebSearcher providers (Serper default + Keenable opt-in)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import leann.react_agent
import pytest
import requests
from leann.api import SearchResult
from leann.cli import LeannCLI
from leann.react_agent import ReActAgent, create_react_agent
from leann.web_search import WebSearcher, resolve_web_search_provider


def _mock_response(payload: object, status_error: Exception | None = None) -> MagicMock:
    response = MagicMock()
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    response.json.return_value = payload
    response.text = "fetched markdown content"
    return response


def _make_searcher() -> MagicMock:
    searcher = MagicMock()
    searcher.search.return_value = [
        SearchResult(
            id="1",
            score=0.92,
            text="LEANN stores a pruned graph to save storage.",
            metadata={"source": "docs"},
        )
    ]
    return searcher


# ── 1. Provider resolution & validation ───────────────────────────────


def test_resolve_provider_defaults_to_serper():
    with patch.dict("os.environ", {}, clear=True):
        assert resolve_web_search_provider() == "serper"
        assert resolve_web_search_provider(None) == "serper"


def test_resolve_provider_reads_env_and_normalizes():
    with patch.dict("os.environ", {"LEANN_WEB_SEARCH_PROVIDER": "  Keenable  "}, clear=True):
        assert resolve_web_search_provider() == "keenable"
        assert resolve_web_search_provider("serper") == "serper"


def test_resolve_provider_blank_env_falls_back_to_serper():
    with patch.dict("os.environ", {"LEANN_WEB_SEARCH_PROVIDER": "   "}, clear=True):
        assert resolve_web_search_provider() == "serper"


@pytest.mark.parametrize("bad_provider", ["", "   ", "duckduckgo", "google"])
def test_resolve_provider_rejects_invalid_explicit_value(bad_provider):
    with pytest.raises(ValueError, match="Unsupported web search provider"):
        resolve_web_search_provider(bad_provider)


def test_resolve_provider_rejects_invalid_env_value():
    with (
        patch.dict("os.environ", {"LEANN_WEB_SEARCH_PROVIDER": "bing"}, clear=True),
        pytest.raises(ValueError, match="serper, keenable"),
    ):
        WebSearcher()


# ── 2. Serper provider (default, backward-compatible) ─────────────────


def test_serper_default_request_and_parsing():
    response = _mock_response(
        {
            "organic": [
                {"title": "Result 1", "link": "https://a.example", "snippet": "Snippet 1"},
                {"title": "Result 2", "link": "https://b.example", "snippet": "Snippet 2"},
                {"title": "Result 3", "link": "https://c.example", "snippet": "Snippet 3"},
            ]
        }
    )

    with (
        patch.dict("os.environ", {"SERPER_API_KEY": "serper-env-key"}, clear=True),
        patch("requests.request", return_value=response) as mock_request,
    ):
        searcher = WebSearcher()
        results = searcher.search("leann vector db", top_k=2)

    assert searcher.provider == "serper"
    assert results == [
        {"title": "Result 1", "link": "https://a.example", "snippet": "Snippet 1"},
        {"title": "Result 2", "link": "https://b.example", "snippet": "Snippet 2"},
    ]
    mock_request.assert_called_once()
    call_args, call_kwargs = mock_request.call_args
    assert call_args == ("POST", "https://google.serper.dev/search")
    assert call_kwargs["headers"] == {
        "X-API-KEY": "serper-env-key",
        "Content-Type": "application/json",
    }
    assert json.loads(call_kwargs["data"]) == {"q": "leann vector db", "num": 2}
    assert call_kwargs["timeout"] == 8


def test_serper_missing_key_ignores_keenable_key():
    with (
        patch.dict("os.environ", {"KEENABLE_API_KEY": "keenable-only-key"}, clear=True),
        patch("requests.request") as mock_request,
    ):
        searcher = WebSearcher()
        results = searcher.search("test")

    assert searcher.provider == "serper"
    assert searcher.api_key is None
    assert results == [{"title": "Error", "link": "", "snippet": "Missing SERPER_API_KEY env var"}]
    mock_request.assert_not_called()


# ── 3. Keenable provider (opt-in) ─────────────────────────────────────


def test_keenable_request_and_response_mapping():
    response = _mock_response(
        {
            "results": [
                {
                    "title": "LEANN Release",
                    "url": "https://github.com/StarTrail-org/LEANN",
                    "snippet": "Latest release notes.",
                    "extra": "ignored",
                },
                {
                    "title": "Second Hit",
                    "url": "https://docs.example/leann",
                    "snippet": "More details.",
                },
                {
                    "title": "Third Hit",
                    "url": "https://third.example",
                    "snippet": "Should be capped by top_k.",
                },
            ]
        }
    )

    with (
        patch.dict("os.environ", {"KEENABLE_API_KEY": "keenable-env-key"}, clear=True),
        patch("requests.request", return_value=response) as mock_request,
    ):
        searcher = WebSearcher(provider="keenable")
        results = searcher.search("latest release", top_k=2)

    assert searcher.provider == "keenable"
    assert results == [
        {
            "title": "LEANN Release",
            "link": "https://github.com/StarTrail-org/LEANN",
            "snippet": "Latest release notes.",
        },
        {
            "title": "Second Hit",
            "link": "https://docs.example/leann",
            "snippet": "More details.",
        },
    ]
    mock_request.assert_called_once()
    call_args, call_kwargs = mock_request.call_args
    assert call_args == ("POST", "https://api.keenable.ai/v1/search")
    assert call_kwargs["headers"] == {
        "X-API-Key": "keenable-env-key",
        "Content-Type": "application/json",
    }
    assert json.loads(call_kwargs["data"]) == {"query": "latest release", "max_results": 2}
    assert call_kwargs["timeout"] == 8


def test_keenable_missing_key_ignores_serper_key():
    with (
        patch.dict("os.environ", {"SERPER_API_KEY": "serper-only-key"}, clear=True),
        patch("requests.request") as mock_request,
    ):
        searcher = WebSearcher(provider="keenable")
        results = searcher.search("test")

    assert searcher.provider == "keenable"
    assert searcher.api_key is None
    assert results == [
        {"title": "Error", "link": "", "snippet": "Missing KEENABLE_API_KEY env var"}
    ]
    mock_request.assert_not_called()


def test_keenable_http_error_and_timeout_return_error_result():
    searcher = WebSearcher(api_key="bad-key", provider="keenable")

    unauthorized = _mock_response(
        {}, status_error=requests.exceptions.HTTPError("401 Unauthorized")
    )
    with patch("requests.request", return_value=unauthorized):
        err = searcher.search("test")
    assert err[0]["title"] == "Error"
    assert "401 Unauthorized" in err[0]["snippet"]

    with patch("requests.request", side_effect=requests.exceptions.ReadTimeout("Read timed out")):
        err = searcher.search("test")
    assert err[0]["title"] == "Error"
    assert "Read timed out" in err[0]["snippet"]


@pytest.mark.parametrize(
    "provider,payload,expected",
    [
        ("keenable", {"results": []}, []),
        ("keenable", {}, []),
        ("keenable", {"results": None}, []),
        ("keenable", ["unexpected-list"], []),
        (
            "keenable",
            {
                "results": [
                    "not-a-dict",
                    {"title": None, "url": "https://a.example", "snippet": None},
                ]
            },
            [{"title": "", "link": "https://a.example", "snippet": ""}],
        ),
        (
            "serper",
            {"organic": ["not-a-dict", {"title": "Doc", "link": None, "snippet": "Text"}]},
            [{"title": "Doc", "link": "", "snippet": "Text"}],
        ),
    ],
)
def test_response_parsing_handles_malformed_or_sparse_payloads(provider, payload, expected):
    searcher = WebSearcher(api_key="test-key", provider=provider)
    with patch("requests.request", return_value=_mock_response(payload)):
        assert searcher.search("query", top_k=5) == expected


@pytest.mark.parametrize("provider", ["serper", "keenable"])
@pytest.mark.parametrize("top_k", [0, -1])
def test_search_non_positive_top_k_short_circuits_without_http(provider, top_k):
    searcher = WebSearcher(api_key="test-key", provider=provider)
    with patch("requests.request") as mock_request:
        assert searcher.search("query", top_k=top_k) == []
    mock_request.assert_not_called()


def test_keenable_caps_max_results_at_50():
    searcher = WebSearcher(api_key="test-key", provider="keenable")
    response = _mock_response(
        {
            "results": [
                {"title": f"Hit {i}", "url": f"https://example.com/{i}", "snippet": f"S{i}"}
                for i in range(60)
            ]
        }
    )
    with patch("requests.request", return_value=response) as mock_request:
        results = searcher.search("query", top_k=60)

    mock_request.assert_called_once()
    assert json.loads(mock_request.call_args.kwargs["data"]) == {
        "query": "query",
        "max_results": 50,
    }
    assert len(results) == 50


@pytest.mark.parametrize("provider", ["serper", "keenable"])
def test_search_redacts_api_key_in_error_output_and_logs(provider, caplog):
    secret = "super-secret-token-12345"
    searcher = WebSearcher(api_key=secret, provider=provider)
    err = requests.exceptions.HTTPError(f"401 Unauthorized for token={secret}")

    with (
        caplog.at_level("ERROR"),
        patch("requests.request", side_effect=err),
    ):
        results = searcher.search("query")

    assert results[0]["title"] == "Error"
    assert secret not in results[0]["snippet"]
    assert "[REDACTED]" in results[0]["snippet"]
    assert secret not in caplog.text
    assert "[REDACTED]" in caplog.text


@pytest.mark.parametrize(
    "provider,env_var", [("serper", "SERPER_API_KEY"), ("keenable", "KEENABLE_API_KEY")]
)
def test_whitespace_only_api_keys_are_treated_as_missing(provider, env_var):
    with patch.dict("os.environ", {env_var: "   \t  "}, clear=True):
        searcher = WebSearcher(api_key="   ", provider=provider)
        agent = ReActAgent(
            searcher=_make_searcher(),
            llm=MagicMock(),
            web_search_provider=provider,
            serper_api_key="   ",
            keenable_api_key="   ",
        )

    assert searcher.api_key is None
    assert agent.web_search_available is False


def test_api_key_surrounding_whitespace_is_stripped():
    response = _mock_response({"results": []})
    with (
        patch.dict("os.environ", {"KEENABLE_API_KEY": "  trimmed-key  "}, clear=True),
        patch("requests.request", return_value=response) as mock_request,
    ):
        searcher = WebSearcher(provider="keenable")
        searcher.search("query")

    assert searcher.api_key == "trimmed-key"
    assert mock_request.call_args.kwargs["headers"]["X-API-Key"] == "trimmed-key"


@pytest.mark.parametrize("provider", ["serper", "keenable"])
def test_malformed_json_response_returns_error_result(provider):
    searcher = WebSearcher(api_key="test-key", provider=provider)
    response = _mock_response({})
    response.json.side_effect = ValueError("Expecting value: line 1 column 1 (char 0)")

    with patch("requests.request", return_value=response):
        results = searcher.search("query")

    assert results[0]["title"] == "Error"
    assert "Expecting value" in results[0]["snippet"]


# ── 4. ReActAgent & create_react_agent integration ────────────────────


def test_react_agent_with_keenable_executes_web_search_and_visit_page():
    searcher = _make_searcher()
    mock_llm = MagicMock()
    mock_llm.ask.side_effect = [
        'Thought: Check release notes.\nAction: web_search("LEANN latest release")',
        'Thought: Read the page.\nAction: visit_page("https://example.com/release")',
        "Thought: Ready.\nAction: Final Answer: Release v0.3.9 adds Keenable support.",
    ]

    keenable_resp = _mock_response(
        {
            "results": [
                {
                    "title": "LEANN v0.3.9",
                    "url": "https://example.com/release",
                    "snippet": "Adds Keenable search support.",
                }
            ]
        }
    )
    jina_resp = _mock_response({})

    with (
        patch.dict("os.environ", {"KEENABLE_API_KEY": "keenable-key"}, clear=True),
        patch("requests.request", return_value=keenable_resp) as mock_post,
        patch("requests.get", return_value=jina_resp) as mock_get,
    ):
        agent = ReActAgent(
            searcher=searcher,
            llm=mock_llm,
            max_iterations=4,
            web_search_provider="keenable",
        )
        assert agent.web_search_available is True
        answer = agent.run("What changed in the latest release?", top_k=3)

    assert "Keenable" in answer
    assert len(agent.search_history) == 2
    assert agent.search_history[0]["source"] == "web"
    assert agent.search_history[0]["results_count"] == 1
    assert agent.search_history[1]["action"] == "visit_page:https://example.com/release"

    second_prompt = mock_llm.ask.call_args_list[1].args[0]
    assert "Title: LEANN v0.3.9" in second_prompt
    assert "Link: https://example.com/release" in second_prompt
    assert "Snippet: Adds Keenable search support." in second_prompt

    mock_post.assert_called_once()
    assert mock_post.call_args.args == ("POST", "https://api.keenable.ai/v1/search")
    mock_get.assert_called_once()
    assert mock_get.call_args.args == ("https://r.jina.ai/https://example.com/release",)


def test_react_agent_keenable_without_key_is_local_only_even_with_serper_key():
    searcher = _make_searcher()
    mock_llm = MagicMock()
    mock_llm.ask.side_effect = [
        'Thought: Try web anyway.\nAction: web_search("latest news")',
        "Thought: Fall back to local.\nAction: Final Answer: Local only.",
    ]

    with patch.dict("os.environ", {"SERPER_API_KEY": "serper-key"}, clear=True):
        agent = ReActAgent(
            searcher=searcher,
            llm=mock_llm,
            max_iterations=3,
            serper_api_key="explicit-serper-key",
            web_search_provider="keenable",
        )
        assert agent.web_search_available is False
        prompt = agent._create_react_prompt("question", 1, [])
        assert "not available" in prompt
        answer = agent.run("question", top_k=2)

    assert answer == "Local only."
    retry_prompt = mock_llm.ask.call_args_list[1].args[0]
    assert "no KEENABLE_API_KEY configured" in retry_prompt


def test_react_agent_accepts_explicit_keenable_api_key():
    with patch.dict("os.environ", {}, clear=True):
        agent = ReActAgent(
            searcher=_make_searcher(),
            llm=MagicMock(),
            web_search_provider="keenable",
            keenable_api_key="explicit-keenable-key",
        )

    assert agent.web_search_available is True
    assert agent.web_searcher.provider == "keenable"
    assert agent.web_searcher.api_key == "explicit-keenable-key"


def test_react_agent_invalid_provider_raises():
    with pytest.raises(ValueError, match="Unsupported web search provider"):
        ReActAgent(
            searcher=_make_searcher(),
            llm=MagicMock(),
            web_search_provider="unknown",
        )


def test_create_react_agent_forwards_web_search_provider_and_key():
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("leann.react_agent.LeannSearcher", return_value=_make_searcher()),
        patch("leann.react_agent.get_llm", return_value=MagicMock()),
    ):
        agent = create_react_agent(
            index_path="dummy.leann",
            llm_config={"type": "simulated"},
            web_search_provider="keenable",
            keenable_api_key="k-key",
        )

    assert agent.web_searcher.provider == "keenable"
    assert agent.web_searcher.api_key == "k-key"
    assert agent.web_search_available is True


# ── 5. CLI leann react flags & env var ────────────────────────────────


def test_cli_react_forwards_keenable_flags(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEANN_WEB_SEARCH_PROVIDER", raising=False)
    captured = {}

    class _FakeAgent:
        web_search_available = True
        search_history = []
        web_searcher = MagicMock(provider_display_name="Keenable")

        def run(self, query, top_k=5):
            return "answer"

    def fake_create_react_agent(**kwargs):
        captured.update(kwargs)
        return _FakeAgent()

    monkeypatch.setattr(leann.react_agent, "create_react_agent", fake_create_react_agent)

    cli = LeannCLI()
    monkeypatch.setattr(cli, "index_exists", lambda name: True)
    args = cli.create_parser().parse_args(
        [
            "react",
            "my-docs",
            "what changed?",
            "--web-search-provider",
            "keenable",
            "--keenable-api-key",
            "cli-keenable-key",
        ]
    )

    asyncio.run(cli.react_agent(args))

    assert captured["web_search_provider"] == "keenable"
    assert captured["keenable_api_key"] == "cli-keenable-key"
    out = capsys.readouterr().out
    assert "Web search enabled (Keenable API key detected)" in out


def test_cli_react_uses_env_var_when_flag_omitted(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEANN_WEB_SEARCH_PROVIDER", "keenable")
    captured = {}

    class _FakeAgent:
        web_search_available = False
        search_history = []
        web_searcher = MagicMock(provider_display_name="Keenable")

        def run(self, query, top_k=5):
            return "answer"

    def fake_create_react_agent(**kwargs):
        captured.update(kwargs)
        return _FakeAgent()

    monkeypatch.setattr(leann.react_agent, "create_react_agent", fake_create_react_agent)

    cli = LeannCLI()
    monkeypatch.setattr(cli, "index_exists", lambda name: True)
    args = cli.create_parser().parse_args(["react", "my-docs", "what changed?"])

    asyncio.run(cli.react_agent(args))

    assert captured["web_search_provider"] == "keenable"
    out = capsys.readouterr().out
    assert "Local search only (no Keenable API key)" in out


def test_cli_react_rejects_invalid_provider_flag():
    cli = LeannCLI()
    with pytest.raises(SystemExit):
        cli.create_parser().parse_args(
            ["react", "my-docs", "question", "--web-search-provider", "invalid"]
        )


def test_cli_react_rejects_invalid_provider_env(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEANN_WEB_SEARCH_PROVIDER", "invalid")

    cli = LeannCLI()
    monkeypatch.setattr(cli, "index_exists", lambda name: True)
    args = cli.create_parser().parse_args(["react", "my-docs", "question"])

    with pytest.raises(SystemExit) as exc_info:
        asyncio.run(cli.react_agent(args))

    assert exc_info.value.code == 1
    assert "Unsupported web search provider" in capsys.readouterr().out
