"""OpenAI-style chat providers must still return the completion when the server omits ``usage``.

``usage`` is optional in the chat completions schema, and OpenAI-compatible servers
(llama.cpp, LM Studio, assorted gateways) often leave it out. The providers print the
token counts for the user, and reading them off a missing ``usage`` used to raise inside
the try block, so a good completion was replaced by an "Error: Could not get a response"
string.
"""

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


def _client_without_usage() -> openai.OpenAI:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=_BODY_WITHOUT_USAGE))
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
