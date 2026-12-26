"""Ollama reads a model name without a tag as ":latest", so LEANN must accept it too."""

import pytest
from leann import chat


@pytest.fixture
def ollama(monkeypatch):
    """Stub the installed models and record the names looked up in the remote library."""
    lookups = []

    def check_remote(name):
        lookups.append(name)
        return False, []

    monkeypatch.setattr(
        chat,
        "check_ollama_models",
        lambda host: ["llama3:latest", "qwen3:8b", "localhost:5000/team/phi:latest"],
    )
    monkeypatch.setattr(chat, "check_ollama_model_exists_remotely", check_remote)
    return lookups


@pytest.mark.parametrize("name", ["llama3", "llama3:latest", "qwen3:8b", "localhost:5000/team/phi"])
def test_installed_model_is_accepted(ollama, name):
    assert chat.validate_model_and_suggest(name, "ollama") is None
    assert ollama == []


def test_untagged_name_does_not_match_another_tag(ollama):
    # `ollama run qwen3` pulls qwen3:latest; it does not use the installed qwen3:8b.
    error = chat.validate_model_and_suggest("qwen3", "ollama")

    assert error is not None
    assert "Model 'qwen3:latest' not found" in error
    assert "qwen3:8b" in error
    assert ollama == ["qwen3:latest"]
