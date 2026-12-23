"""HTTP calls in web search and Ollama startup must carry timeouts.

Without a timeout, a stalled server leaves ``requests`` waiting forever. These
tests run without LEANN's compiled backends and without network access.
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

_LEANN_SRC = os.path.join(os.path.dirname(__file__), "..", "packages", "leann-core", "src")
if _LEANN_SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_LEANN_SRC))

if "leann" not in sys.modules:
    import types

    _stub = types.ModuleType("leann")
    _stub.__path__ = [os.path.join(os.path.abspath(_LEANN_SRC), "leann")]
    sys.modules["leann"] = _stub

pytest.importorskip("requests")
import requests  # noqa: E402
from leann.chat import OllamaChat  # noqa: E402
from leann.web_search import WebSearcher  # noqa: E402


def _ok_response():
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"organic": []}
    response.text = "page content"
    return response


def test_serper_search_sets_timeout():
    searcher = WebSearcher(api_key="test-key")

    with patch("requests.request", return_value=_ok_response()) as mock_request:
        assert searcher.search("query") == []

    mock_request.assert_called_once()
    assert mock_request.call_args.kwargs["timeout"] == 8


def test_serper_search_timeout_returns_error_message():
    searcher = WebSearcher(api_key="test-key")

    with patch(
        "requests.request",
        side_effect=requests.exceptions.ReadTimeout("Read timed out"),
    ):
        results = searcher.search("query")

    assert results[0]["title"] == "Error"
    assert "Read timed out" in results[0]["snippet"]


def test_jina_page_fetch_sets_timeout():
    searcher = WebSearcher(api_key="test-key")

    with patch("requests.get", return_value=_ok_response()) as mock_get:
        assert searcher.get_page_content("https://example.com") == "page content"

    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["timeout"] == (5, 30)


def test_jina_page_fetch_timeout_returns_error_message():
    searcher = WebSearcher(api_key="test-key")

    with patch(
        "requests.get",
        side_effect=requests.exceptions.ReadTimeout("Read timed out"),
    ):
        result = searcher.get_page_content("https://example.com")

    assert result.startswith("Error fetching content:")
    assert "Read timed out" in result


def test_ollama_host_check_sets_timeout():
    host = "http://ollama.invalid"

    with (
        patch("requests.get", return_value=_ok_response()) as mock_get,
        patch("leann.chat.validate_model_and_suggest", return_value=None),
    ):
        OllamaChat(model="llama3:8b", host=host)

    mock_get.assert_called_once_with(host, timeout=5)


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ReadTimeout("Read timed out"),
        requests.exceptions.ConnectTimeout("Connection timed out"),
    ],
)
def test_ollama_host_check_timeout_raises_connection_error(error):
    with (
        patch("requests.get", side_effect=error),
        patch("leann.chat.validate_model_and_suggest", return_value=None),
        pytest.raises(ConnectionError, match="Timed out connecting to Ollama"),
    ):
        OllamaChat(model="llama3:8b", host="http://ollama.invalid")
