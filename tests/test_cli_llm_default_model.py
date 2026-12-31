import asyncio

import leann.cli
import leann.react_agent
import pytest
from leann.cli import LeannCLI


class _CapturedError(Exception):
    pass


def _capture_llm_config(tmp_path, monkeypatch, argv, handler, module, factory):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_factory(**kwargs):
        captured.update(kwargs["llm_config"])
        raise _CapturedError

    monkeypatch.setattr(module, factory, fake_factory)

    cli = LeannCLI()
    monkeypatch.setattr(cli, "index_exists", lambda name: True)
    args = cli.create_parser().parse_args(argv)

    with pytest.raises(_CapturedError):
        asyncio.run(getattr(cli, handler)(args))

    return captured


@pytest.mark.parametrize(
    "command, handler, module, factory",
    [
        ("ask", "ask_questions", leann.cli, "LeannChat"),
        ("react", "react_agent", leann.react_agent, "create_react_agent"),
    ],
)
@pytest.mark.parametrize(
    "provider",
    ["openai", "anthropic", "litellm", "minimax", "novita", "atlascloud"],
)
def test_non_ollama_provider_without_model_does_not_receive_qwen_default(
    tmp_path, monkeypatch, command, handler, module, factory, provider
):
    captured = _capture_llm_config(
        tmp_path,
        monkeypatch,
        [command, "my-docs", "a question", "--llm", provider],
        handler,
        module,
        factory,
    )

    assert captured.get("model") is None


@pytest.mark.parametrize(
    "command, handler, module, factory",
    [
        ("ask", "ask_questions", leann.cli, "LeannChat"),
        ("react", "react_agent", leann.react_agent, "create_react_agent"),
    ],
)
def test_ollama_without_model_keeps_qwen_default(
    tmp_path, monkeypatch, command, handler, module, factory
):
    captured = _capture_llm_config(
        tmp_path,
        monkeypatch,
        [command, "my-docs", "a question", "--llm", "ollama"],
        handler,
        module,
        factory,
    )

    assert captured["model"] == "qwen3:8b"


@pytest.mark.parametrize(
    "command, handler, module, factory",
    [
        ("ask", "ask_questions", leann.cli, "LeannChat"),
        ("react", "react_agent", leann.react_agent, "create_react_agent"),
    ],
)
def test_explicit_model_is_forwarded(tmp_path, monkeypatch, command, handler, module, factory):
    captured = _capture_llm_config(
        tmp_path,
        monkeypatch,
        [command, "my-docs", "a question", "--llm", "openai", "--model", "gpt-4o-mini"],
        handler,
        module,
        factory,
    )

    assert captured["model"] == "gpt-4o-mini"
