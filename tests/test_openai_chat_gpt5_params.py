"""
Tests for the request parameters OpenAIChat sends to reasoning models.

These tests exercise OpenAIChat without triggering LEANN's compiled backend
imports, and without any network access.
"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_LEANN_SRC = os.path.join(os.path.dirname(__file__), "..", "packages", "leann-core", "src")
if _LEANN_SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_LEANN_SRC))

if "leann" not in sys.modules:
    import types

    _stub = types.ModuleType("leann")
    _stub.__path__ = [os.path.join(os.path.abspath(_LEANN_SRC), "leann")]
    sys.modules["leann"] = _stub

pytest.importorskip("openai")


def _sent_params(mock_openai_cls, model, **kwargs):
    from leann.chat import OpenAIChat

    create = mock_openai_cls.return_value.chat.completions.create
    create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
        usage=SimpleNamespace(total_tokens=2, prompt_tokens=1, completion_tokens=1),
    )

    assert OpenAIChat(model=model, api_key="test-key").ask("hi", **kwargs) == "ok"
    return create.call_args.kwargs


@pytest.mark.parametrize(
    "model",
    [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5.4",
        "openai/gpt-5.5",
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "openai/gpt-6.1-sol",
    ],
)
@patch("openai.OpenAI")
def test_gpt5_uses_max_completion_tokens_and_default_temperature(mock_openai_cls, model):
    params = _sent_params(mock_openai_cls, model, max_tokens=256)

    assert "max_tokens" not in params
    assert params["max_completion_tokens"] == 256
    assert params["temperature"] == 1.0


@patch("openai.OpenAI")
def test_non_reasoning_model_keeps_max_tokens(mock_openai_cls):
    params = _sent_params(mock_openai_cls, "gpt-4o", max_tokens=256)

    assert params["max_tokens"] == 256
    assert "max_completion_tokens" not in params
    assert params["temperature"] == 0.7


@pytest.mark.parametrize(
    "model", ["gpt-5", "gpt-5-mini", "openai/gpt-5.5", "gpt-6-luna", "o3-mini"]
)
@patch("openai.OpenAI")
def test_reasoning_model_gets_no_default_completion_limit(mock_openai_cls, model):
    # max_completion_tokens also counts reasoning tokens (#542)
    params = _sent_params(mock_openai_cls, model)

    assert "max_completion_tokens" not in params
    assert "max_tokens" not in params


@pytest.mark.parametrize(
    ("model", "limit_param"),
    [("gpt-5-chat-latest", "max_completion_tokens"), ("gpt-4o", "max_tokens")],
)
@patch("openai.OpenAI")
def test_non_reasoning_model_keeps_default_limit(mock_openai_cls, model, limit_param):
    params = _sent_params(mock_openai_cls, model)

    assert params[limit_param] == 1000


@pytest.mark.parametrize(
    "model",
    [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5.4",
        "openai/gpt-5.5",
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "openai/gpt-6.1-sol",
    ],
)
@patch("openai.OpenAI")
def test_gpt5_thinking_budget_sets_reasoning_effort(mock_openai_cls, model):
    params = _sent_params(mock_openai_cls, model, thinking_budget="high")

    assert params["reasoning_effort"] == "high"
    assert "thinking_budget" not in params


@pytest.mark.parametrize("model", ["gpt-5-chat-latest", "gpt-5.2-chat-latest", "gpt-4o"])
@patch("openai.OpenAI")
def test_non_reasoning_model_ignores_thinking_budget(mock_openai_cls, model):
    params = _sent_params(mock_openai_cls, model, thinking_budget="high")

    assert "reasoning_effort" not in params
    assert "thinking_budget" not in params
