"""Ollama and Gemini warn when the provider cuts a reply off at the token limit.

The other providers in ``leann.chat`` print "The query is exceeding the maximum
allowed number of tokens" before returning the partial text. Ollama's
``done_reason`` and Gemini's ``finish_reason`` were ignored, so a truncated
reply was returned as if it were complete.
"""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from leann.chat import GeminiChat, OllamaChat

_WARNING = "The query is exceeding the maximum allowed number of tokens"


def _ollama_chat():
    chat = object.__new__(OllamaChat)
    chat.model = "test-model"
    chat.host = "http://ollama.invalid"
    return chat


def _gemini_chat(response):
    chat = object.__new__(GeminiChat)
    chat.model = "test-model"
    chat.client = Mock()
    chat.client.models.generate_content.return_value = response
    return chat


def test_ollama_truncated_reply_warns_and_returns_text(capsys):
    response = SimpleNamespace(
        text=json.dumps({"response": " partial answer", "done": True, "done_reason": "length"}),
        raise_for_status=Mock(),
    )

    with patch("requests.post", return_value=response):
        assert _ollama_chat().ask("What is the answer?") == " partial answer"

    assert _WARNING in capsys.readouterr().out


def test_ollama_complete_reply_does_not_warn(capsys):
    response = SimpleNamespace(
        text=json.dumps({"response": " complete answer", "done": True, "done_reason": "stop"}),
        raise_for_status=Mock(),
    )

    with patch("requests.post", return_value=response):
        assert _ollama_chat().ask("What is the answer?") == " complete answer"

    assert _WARNING not in capsys.readouterr().out


def test_gemini_truncated_reply_warns_and_returns_text(capsys):
    types = pytest.importorskip("google.genai.types")
    response = SimpleNamespace(
        text=" partial answer ",
        candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
    )

    assert _gemini_chat(response).ask("What is the answer?") == "partial answer"

    assert _WARNING in capsys.readouterr().out


def test_gemini_complete_reply_does_not_warn(capsys):
    types = pytest.importorskip("google.genai.types")
    response = SimpleNamespace(
        text=" complete answer ",
        candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
    )

    assert _gemini_chat(response).ask("What is the answer?") == "complete answer"

    assert _WARNING not in capsys.readouterr().out
