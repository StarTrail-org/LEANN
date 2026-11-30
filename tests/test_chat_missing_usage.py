"""OpenAI-style chat providers and the optional ``usage`` field of a chat completion.

``usage`` is ``Optional[CompletionUsage]`` in the openai SDK's ``ChatCompletion``. The
providers report the token counts, and reading them off a missing ``usage`` used to raise
inside the try block, so a good completion was replaced by an "Error: Could not get a
response" string. When ``usage`` is present the counts must still be reported: printed
for OpenAI and MiniMax, logged for Novita and Atlas Cloud.
"""

import logging
from unittest.mock import patch

import httpx
import openai
import pytest
from leann.chat import AtlasCloudChat, MiniMaxChat, NovitaChat, OpenAIChat

_BODY_WITHOUT_USAGE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "The answer is 42."},
        }
    ],
}


_USAGE = {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}
_EXPECTED_COUNTS = "Total tokens = 12, prompt tokens = 7, completion tokens = 5"

_PRINTING_PROVIDERS = [OpenAIChat, MiniMaxChat]
_LOGGING_PROVIDERS = [NovitaChat, AtlasCloudChat]


def _client_without_usage() -> openai.OpenAI:
    return _client_returning(_BODY_WITHOUT_USAGE)


def _client_returning(body: dict) -> openai.OpenAI:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    return openai.OpenAI(
        api_key="test-key",
        base_url="http://llm.invalid/v1",
        http_client=httpx.Client(transport=transport),
    )


@pytest.mark.parametrize("chat_cls", [OpenAIChat, MiniMaxChat, NovitaChat, AtlasCloudChat])
def test_completion_without_usage_is_returned(chat_cls):
    chat = chat_cls(api_key="test-key")
    chat.client = _client_without_usage()

    assert chat.ask("What is the answer?") == "The answer is 42."


@pytest.mark.parametrize("chat_cls", _PRINTING_PROVIDERS)
def test_usage_counts_are_printed(chat_cls, capsys):
    chat = chat_cls(api_key="test-key")
    chat.client = _client_returning({**_BODY_WITHOUT_USAGE, "usage": _USAGE})

    assert chat.ask("What is the answer?") == "The answer is 42."
    assert _EXPECTED_COUNTS in capsys.readouterr().out


@pytest.mark.parametrize("chat_cls", _PRINTING_PROVIDERS)
def test_usage_counts_go_through_the_current_print(chat_cls):
    chat = chat_cls(api_key="test-key")
    chat.client = _client_returning({**_BODY_WITHOUT_USAGE, "usage": _USAGE})

    with patch("builtins.print") as patched_print:
        chat.ask("What is the answer?")

    patched_print.assert_any_call(_EXPECTED_COUNTS)


@pytest.mark.parametrize("chat_cls", _LOGGING_PROVIDERS)
def test_usage_counts_are_logged(chat_cls, caplog):
    chat = chat_cls(api_key="test-key")
    chat.client = _client_returning({**_BODY_WITHOUT_USAGE, "usage": _USAGE})

    with caplog.at_level(logging.INFO, logger="leann.chat"):
        assert chat.ask("What is the answer?") == "The answer is 42."

    assert _EXPECTED_COUNTS in caplog.text
