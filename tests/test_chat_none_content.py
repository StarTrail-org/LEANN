"""Regression tests for OpenAI-compatible responses with empty message content."""

import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

_LEANN_SRC = os.path.join(os.path.dirname(__file__), "..", "packages", "leann-core", "src")
if _LEANN_SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_LEANN_SRC))

if "leann" not in sys.modules:
    _stub = types.ModuleType("leann")
    _stub.__path__ = [os.path.join(os.path.abspath(_LEANN_SRC), "leann")]
    sys.modules["leann"] = _stub

if "litellm" not in sys.modules:
    _fake_litellm = types.ModuleType("litellm")
    _fake_litellm.__dict__["completion"] = MagicMock(name="litellm.completion")
    _fake_litellm.__dict__["supports_reasoning"] = MagicMock(name="litellm.supports_reasoning")
    sys.modules["litellm"] = _fake_litellm


def _none_content_response():
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = None
    response.choices[0].finish_reason = "length"
    response.usage = None
    return response


@pytest.mark.parametrize(
    "chat_cls_name",
    ["OpenAIChat", "MiniMaxChat", "NovitaChat", "AtlasCloudChat"],
)
def test_openai_compatible_none_content_returns_empty_string(chat_cls_name):
    from leann import chat as chat_module

    chat_cls = getattr(chat_module, chat_cls_name)
    with patch("openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = _none_content_response()

        result = chat_cls(api_key="test-key").ask("Hello")

    assert result == ""


def test_litellm_none_content_returns_empty_string():
    from leann.chat import LiteLLMChat

    with patch("litellm.completion", return_value=_none_content_response()):
        result = LiteLLMChat().ask("Hello")

    assert result == ""
