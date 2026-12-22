"""Provider failures must raise ChatError, never return an error string (#542 part 2).

Each binding used to catch every exception and return
``"Error: Could not get a response from ..."``. The ReAct loop parsed that
string, found no ``Action:``, and returned it as the final answer, discarding
the observations gathered so far.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from leann.chat import (
    AnthropicChat,
    AtlasCloudChat,
    ChatError,
    GeminiChat,
    LiteLLMChat,
    MiniMaxChat,
    NovitaChat,
    OllamaChat,
    OpenAIChat,
)
from leann.react_agent import ReActAgent

_PROVIDER_ERROR = RuntimeError("provider is down")


def _bare(chat_cls):
    """Instance without __init__ (no network, no API keys)."""
    chat = object.__new__(chat_cls)
    chat.model = "test-model"
    return chat


@pytest.mark.parametrize("chat_cls", [OpenAIChat, MiniMaxChat, NovitaChat, AtlasCloudChat])
def test_openai_style_binding_raises_chat_error(chat_cls):
    chat = _bare(chat_cls)
    chat.client = Mock()
    chat.client.chat.completions.create.side_effect = _PROVIDER_ERROR

    with pytest.raises(ChatError, match="Could not get a response") as excinfo:
        chat.ask("What is the answer?")

    assert excinfo.value.__cause__ is _PROVIDER_ERROR


def test_litellm_binding_raises_chat_error(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(completion=Mock(side_effect=_PROVIDER_ERROR)),
    )
    chat = _bare(LiteLLMChat)
    chat.api_key = None
    chat.base_url = None

    with pytest.raises(ChatError, match="Could not get a response from LiteLLM") as excinfo:
        chat.ask("What is the answer?")

    assert excinfo.value.__cause__ is _PROVIDER_ERROR


def test_anthropic_binding_raises_chat_error():
    chat = _bare(AnthropicChat)
    chat.client = Mock()
    chat.client.messages.create.side_effect = _PROVIDER_ERROR

    with pytest.raises(ChatError, match="Could not get a response from Anthropic") as excinfo:
        chat.ask("What is the answer?")

    assert excinfo.value.__cause__ is _PROVIDER_ERROR


def test_gemini_binding_raises_chat_error():
    pytest.importorskip("google.genai")
    chat = _bare(GeminiChat)
    chat.client = Mock()
    chat.client.models.generate_content.side_effect = _PROVIDER_ERROR

    with pytest.raises(ChatError, match="Could not get a response from Gemini") as excinfo:
        chat.ask("What is the answer?")

    assert excinfo.value.__cause__ is _PROVIDER_ERROR


def test_ollama_binding_raises_chat_error(monkeypatch):
    requests = pytest.importorskip("requests")
    chat = _bare(OllamaChat)
    chat.host = "http://ollama.invalid"
    monkeypatch.setattr(
        requests,
        "post",
        Mock(side_effect=requests.exceptions.ConnectionError("connection refused")),
    )

    with pytest.raises(ChatError, match="Could not get a response from Ollama"):
        chat.ask("What is the answer?")


class _FailingOnSecondCallLLM:
    """First reply searches; the second call fails like a provider outage."""

    def __init__(self):
        self.calls = 0

    def ask(self, prompt, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return 'Thought: Search first.\nAction: leann_search("deployment notes")'
        raise ChatError("Could not get a response from OpenAI. Details: provider is down")


def _agent_with(llm, max_iterations=5):
    searcher = Mock()
    searcher.search.return_value = [SimpleNamespace(score=0.9, text="an observation", metadata={})]
    return ReActAgent(searcher=searcher, llm=llm, max_iterations=max_iterations)


def test_react_loop_does_not_return_provider_error_as_final_answer():
    agent = _agent_with(_FailingOnSecondCallLLM())

    with pytest.raises(ChatError, match="iteration 2"):
        agent.run("What changed?")

    # The observation from iteration 1 was gathered and kept in history;
    # the run stopped with an error instead of inventing a final answer.
    assert len(agent.search_history) == 1
    assert agent.search_history[0]["results_count"] == 1


def test_react_final_answer_call_failure_raises_chat_error():
    agent = _agent_with(_FailingOnSecondCallLLM(), max_iterations=1)

    with pytest.raises(ChatError, match="final answer"):
        agent.run("What changed?")
