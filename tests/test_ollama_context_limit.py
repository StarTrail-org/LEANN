"""Unit tests for Ollama/LM Studio context limit discovery with OpenAI-compatible base URLs."""

from unittest.mock import MagicMock, patch

import pytest
from leann.embedding_compute import (
    _query_ollama_context_limit,
    _token_limit_cache,
    compute_embeddings_openai,
    get_model_token_limit,
)


@pytest.fixture(autouse=True)
def clear_token_limit_cache():
    """Ensure token limit cache is empty before and after each test."""
    _token_limit_cache.clear()
    yield
    _token_limit_cache.clear()


@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        ("http://localhost:11434/v1", "http://localhost:11434/api/show"),
        ("http://localhost:11434/v1/", "http://localhost:11434/api/show"),
        ("http://localhost:11434/", "http://localhost:11434/api/show"),
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/api/show"),
    ],
)
def test_query_ollama_context_limit_strips_v1_and_trailing_slash(base_url, expected_url):
    """_query_ollama_context_limit must POST to /api/show, not /v1/api/show."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model_info": {"qwen3.context_length": 32768},
    }

    with patch("requests.post", return_value=mock_response) as mock_post:
        limit = _query_ollama_context_limit("qwen3-embedding:0.6b", base_url)

    assert limit == 32768
    mock_post.assert_called_once_with(
        expected_url,
        json={"name": "qwen3-embedding:0.6b"},
        timeout=5,
    )


def test_get_model_token_limit_lmstudio_strips_trailing_slash_before_v1():
    """LM Studio WebSocket URL conversion must handle a trailing slash after /v1."""
    with patch(
        "leann.embedding_compute._query_lmstudio_context_limit",
        return_value=8192,
    ) as mock_lms:
        limit = get_model_token_limit(
            "custom-lmstudio-embed",
            base_url="http://localhost:1234/v1/",
        )

    assert limit == 8192
    mock_lms.assert_called_once_with("custom-lmstudio-embed", "ws://localhost:1234")


def test_compute_embeddings_openai_passes_resolved_base_url_for_token_limit(monkeypatch):
    """compute_embeddings_openai must pass resolved_base_url (from env) to get_model_token_limit."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    mock_embedding = MagicMock()
    mock_embedding.embedding = [0.1, 0.2, 0.3]
    mock_api_response = MagicMock()
    mock_api_response.data = [mock_embedding]

    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = mock_api_response

    with (
        patch("openai.OpenAI", return_value=mock_client),
        patch("leann.embedding_compute.get_model_token_limit", return_value=32768) as mock_limit,
        patch(
            "leann.embedding_compute.truncate_to_token_limit",
            side_effect=lambda texts, _limit: texts,
        ),
    ):
        result = compute_embeddings_openai(
            texts=["hello world"],
            model_name="qwen3-embedding:0.6b",
        )

    assert result.shape == (1, 3)
    mock_limit.assert_called_once_with(
        "qwen3-embedding:0.6b",
        base_url="http://127.0.0.1:11434/v1",
    )
