"""Tests for the reader behind `python -m apps.gemini_rag`, with files as Gemini CLI writes them."""

import json
import sys
from pathlib import Path

import pytest

# Add the parent directory to the path so we can import from apps
sys.path.append(str(Path(__file__).parent.parent))

from apps.gemini_data.gemini_reader import GeminiReader

SESSION = "session-2026-12-01T10-00-0a1b2c3d"
METADATA = {"sessionId": "0a1b2c3d", "projectHash": "f00d", "startTime": "2026-12-01T10:00:00Z"}


def _message(id_, type_, text):
    return {
        "id": id_,
        "timestamp": "2026-12-01T10:00:00Z",
        "type": type_,
        "content": [{"text": text}],
    }


MESSAGES = [
    _message("0", "user", "<session_context>\nToday is Tuesday."),
    _message("1", "user", "How do I merge two dicts?"),
    _message("2", "gemini", "Use the | operator."),
]


@pytest.fixture
def chats(tmp_path):
    folder = tmp_path / "tmp" / "my-project" / "chats"
    folder.mkdir(parents=True)
    return folder


def _write_jsonl(folder, *records):
    lines = [json.dumps(record) for record in (METADATA, *records)]
    (folder / f"{SESSION}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _messages(tmp_path):
    documents = GeminiReader().load_data(str(tmp_path))
    return [document["text"].split("\n\n")[1:] for document in documents]


def test_session_in_the_project_folder(tmp_path, chats):
    _write_jsonl(chats, *MESSAGES)

    assert _messages(tmp_path) == [
        ["USER: How do I merge two dicts?", "GEMINI: Use the | operator."]
    ]


def test_damaged_records_do_not_hide_the_rest(tmp_path, chats):
    _write_jsonl(chats, *MESSAGES, {**MESSAGES[1], "id": "3", "content": 5})
    # The CLI stopped in the middle of a character
    with open(chats / f"{SESSION}.jsonl", "ab") as f:
        f.write('{"id": "4", "type": "user", "content": "€'.encode()[:-1])

    assert _messages(tmp_path) == [
        ["USER: How do I merge two dicts?", "GEMINI: Use the | operator."]
    ]


def test_legacy_json_session_is_read_once_after_it_was_resumed(tmp_path, chats):
    (chats / f"{SESSION}.json").write_text(json.dumps({**METADATA, "messages": MESSAGES}))
    assert _messages(tmp_path) == [
        ["USER: How do I merge two dicts?", "GEMINI: Use the | operator."]
    ]

    _write_jsonl(chats, *MESSAGES, _message("3", "user", "Thanks"))
    assert _messages(tmp_path) == [
        ["USER: How do I merge two dicts?", "GEMINI: Use the | operator.", "USER: Thanks"]
    ]


def test_rewritten_messages_count_once_and_removed_ones_stay(tmp_path, chats):
    _write_jsonl(
        chats,
        *MESSAGES,
        _message("2", "gemini", "Use a | b."),
        {"$set": {"lastUpdated": "2026-12-01T10:01:00Z"}},
        {"$set": None},
        _message("3", "info", "Request cancelled."),
        {"$rewindTo": "2"},
        {"$patch": {"removeIds": ["1"], "orderIds": ["4"]}},
        {"$set": {"messages": [*MESSAGES[:2], _message("4", "user", "Thanks")]}},
    )

    assert _messages(tmp_path) == [
        ["USER: How do I merge two dicts?", "GEMINI: Use a | b.", "USER: Thanks"]
    ]
