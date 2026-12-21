"""Regression coverage for nullable OpenAI-compatible completion text."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from leann.chat import AtlasCloudChat, LiteLLMChat, MiniMaxChat, NovitaChat, OpenAIChat


@pytest.mark.parametrize(
    "chat_cls", [OpenAIChat, MiniMaxChat, NovitaChat, AtlasCloudChat, LiteLLMChat]
)
@pytest.mark.parametrize(
    ("finish_reason", "content", "expected"),
    [("length", None, ""), ("stop", None, ""), ("stop", "  an answer  ", "an answer")],
)
def test_chat_completion_content(
    chat_cls, finish_reason, content, expected, monkeypatch, capsys, caplog
):
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=5, total_tokens=12),
        choices=[
            SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))
        ],
    )
    if chat_cls is LiteLLMChat:
        monkeypatch.setitem(
            sys.modules, "litellm", SimpleNamespace(completion=Mock(return_value=response))
        )
    chat = chat_cls(api_key="test-key")
    if chat_cls is not LiteLLMChat:
        chat.client = Mock()
        chat.client.chat.completions.create.return_value = response

    assert chat.ask("What is the answer?") == expected

    warning = "The query is exceeding the maximum allowed number of tokens"
    if chat_cls in (NovitaChat, AtlasCloudChat):
        assert (warning in caplog.messages) == (finish_reason == "length")
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)
    else:
        assert (warning in capsys.readouterr().out) == (finish_reason == "length")
