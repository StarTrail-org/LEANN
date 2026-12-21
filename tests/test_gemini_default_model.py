"""
Tests for the default model of the Gemini provider.

These tests build the LLM through ``get_llm`` without triggering LEANN's compiled
backend imports, and without any network access.
"""

import os
import sys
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

pytest.importorskip("google.genai")

# Google retired gemini-2.5-flash on the Gemini API on 2026-12-01.
_RETIRED = "gemini-2.5-flash"


class TestGeminiDefaultModel:
    @patch("google.genai.Client")
    def test_class_default_is_not_retired(self, mock_client_cls):
        from leann.chat import GeminiChat

        llm = GeminiChat(api_key="test-key")

        assert llm.model != _RETIRED

    @patch("google.genai.Client")
    def test_factory_default_matches_the_chat_class_default(self, mock_client_cls):
        from leann.chat import GeminiChat, get_llm

        llm = get_llm({"type": "gemini", "api_key": "test-key"})

        assert isinstance(llm, GeminiChat)
        assert llm.model == GeminiChat(api_key="test-key").model
        assert llm.model != _RETIRED

    @patch("google.genai.Client")
    def test_factory_keeps_an_explicit_model(self, mock_client_cls):
        from leann.chat import GeminiChat, get_llm

        llm = get_llm({"type": "gemini", "model": "gemini-3.8-flash", "api_key": "test-key"})

        assert isinstance(llm, GeminiChat)
        assert llm.model == "gemini-3.8-flash"

    @patch("google.genai.Client")
    def test_ask_sends_the_default_model(self, mock_client_cls):
        from types import SimpleNamespace

        from leann.chat import GeminiChat

        generate = mock_client_cls.return_value.models.generate_content
        generate.return_value = SimpleNamespace(text=" the answer ")

        llm = GeminiChat(api_key="test-key")

        assert llm.ask("hi") == "the answer"
        assert generate.call_args.kwargs["model"] == llm.model
        assert generate.call_args.kwargs["model"] != _RETIRED
