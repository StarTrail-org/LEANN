"""Regression tests for the Claude reader that `leann index-claude` and `apps.claude_rag` run."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

# Add the parent directory to the path so we can import from apps
sys.path.append(str(Path(__file__).parent.parent))

from apps.claude_data.claude_reader import ClaudeReader


def _message(sender, content, text=""):
    return {
        "uuid": f"{sender}-message",
        "sender": sender,
        "text": text,
        "content": content,
        "created_at": "2026-12-01T10:00:00Z",
        "attachments": [],
        "files": [],
    }


def _conversation(*messages, name="Python dicts"):
    """A conversation as claude.ai writes it to conversations.json."""
    return {
        "uuid": "conversation-1",
        "name": name,
        "summary": "",
        "created_at": "2026-12-01T10:00:00Z",
        "updated_at": "2026-12-01T10:01:00Z",
        "account": {"uuid": "account-1"},
        "chat_messages": list(messages),
    }


EXPORT = [
    _conversation(
        _message("human", [{"type": "text", "text": "How do I merge two dicts?"}]),
        _message("assistant", [{"type": "text", "text": "Use the | operator."}]),
    )
]


def _load(tmp_path, data, **reader_kwargs):
    export = tmp_path / "conversations.json"
    export.write_text(json.dumps(data), encoding="utf-8")
    return ClaudeReader(**reader_kwargs).load_data(str(export))


def test_official_export_loads_messages_with_roles_and_plain_text(tmp_path):
    docs = _load(tmp_path, EXPORT)

    assert len(docs) == 1
    assert "[You] (2026-12-01T10:00:00Z): How do I merge two dicts?" in docs[0].text
    assert "[Claude] (2026-12-01T10:00:00Z): Use the | operator." in docs[0].text
    assert docs[0].metadata["title"] == "Python dicts"
    assert docs[0].metadata["message_count"] == 2


def test_official_export_zip_ignores_the_other_json_files(tmp_path):
    export = tmp_path / "claude_export.zip"
    with zipfile.ZipFile(export, "w") as archive:
        archive.writestr("conversations.json", json.dumps(EXPORT))
        archive.writestr("users.json", json.dumps([{"uuid": "account-1", "full_name": "A"}]))
        archive.writestr("projects.json", json.dumps([]))

    docs = ClaudeReader().load_data(str(export))

    assert [doc.metadata["title"] for doc in docs] == ["Python dicts"]


def test_separate_messages_keep_their_own_role(tmp_path):
    docs = _load(tmp_path, EXPORT, concatenate_conversations=False)

    assert [doc.metadata["role"] for doc in docs] == ["user", "assistant"]


def test_only_text_blocks_are_indexed(tmp_path):
    blocks = [
        {"type": "thinking", "thinking": "private reasoning"},
        {"type": "text", "text": "First part."},
        {"type": "tool_use", "name": "search", "input": {"query": "tool input"}},
        {"type": "tool_result", "content": [{"type": "text", "text": "tool output"}]},
        {"type": "text", "text": "Second part."},
    ]
    docs = _load(tmp_path, [_conversation(_message("assistant", blocks))])

    assert "First part.\n\nSecond part." in docs[0].text
    for hidden in ("private reasoning", "tool input", "tool output", "'type'"):
        assert hidden not in docs[0].text


def test_message_without_text_blocks_falls_back_to_the_text_field(tmp_path):
    docs = _load(tmp_path, [_conversation(_message("human", [], text="An older message"))])

    assert "An older message" in docs[0].text


def test_message_with_only_tool_blocks_does_not_index_the_text_placeholder(tmp_path):
    placeholder = "This block is not supported on your current device yet."
    data = [
        _conversation(
            _message("human", [{"type": "text", "text": "Look this up"}]),
            _message("assistant", [{"type": "tool_use", "name": "search"}], text=placeholder),
        )
    ]
    docs = _load(tmp_path, data)

    assert docs[0].metadata["message_count"] == 1
    assert placeholder not in docs[0].text


@pytest.mark.parametrize("chat_messages", [[], None])
def test_empty_conversation_does_not_hide_the_others(tmp_path, chat_messages):
    empty = {**_conversation(name="Empty"), "chat_messages": chat_messages}
    docs = _load(tmp_path, [empty, *EXPORT])

    assert [doc.metadata["title"] for doc in docs] == ["Python dicts"]


@pytest.mark.parametrize("key", ["messages", "chat", "conversation"])
def test_other_supported_layouts_still_load(tmp_path, key):
    data = [{"title": "Other", key: [{"role": "user", "content": "A plain string"}]}]
    docs = _load(tmp_path, data)

    assert "[You]: A plain string" in docs[0].text
