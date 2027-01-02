"""Tests for the reader behind `python -m apps.qwen_rag`, with files as Qwen Code writes them."""

import json
import sys
from pathlib import Path

# Add the parent directory to the path so we can import from apps
sys.path.append(str(Path(__file__).parent.parent))

from apps.qwen_data.qwen_reader import QwenReader

SESSION_ID = "0c0a1b2c-0000-4000-8000-000000000001"


def _record(type_, *parts, subtype=None):
    role = "model" if type_ == "assistant" else "user"
    record = {
        "uuid": "8a5a8ed7-3c71-46a6-8242-35b471a80256",
        "sessionId": SESSION_ID,
        "timestamp": "2026-12-02T12:45:17.805Z",
        "type": type_,
        "message": {"role": role, "parts": list(parts)},
    }
    return record if subtype is None else {**record, "subtype": subtype}


def _messages(tmp_path, *records):
    chats = tmp_path / "projects" / "-home-me-my-project" / "chats"
    chats.mkdir(parents=True)
    lines = [json.dumps(record) for record in records]
    (chats / f"{SESSION_ID}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    documents = QwenReader().load_data(str(tmp_path))
    return [document["text"].split("\n\n")[1:] for document in documents]


def test_session_in_the_project_folder(tmp_path):
    messages = _messages(
        tmp_path,
        _record("user", {"text": "How do I merge two dicts?"}),
        _record("assistant", {"text": "Let me think.", "thought": True}, {"text": "Use |."}),
    )

    assert messages == [["USER: How do I merge two dicts?", "ASSISTANT: Use |."]]


def test_only_the_conversation_is_loaded(tmp_path):
    messages = _messages(
        tmp_path,
        _record("user", {"text": "Read a.txt"}),
        _record("system", {"text": "<system-reminder>"}, subtype="permission_context_snapshot"),
        {"type": "system", "subtype": "ui_telemetry", "systemPayload": {}},
        None,
        _record("assistant", {"functionCall": {"name": "read_file", "args": {}}}),
        _record("tool_result", {"functionResponse": {"name": "read_file", "response": {}}}),
        _record("user", {"text": "And b.txt"}, subtype="mid_turn_user_message"),
        _record("user", {"text": "Run the nightly job"}, subtype="cron"),
        _record("assistant", {"text": "Both are empty."}),
    )

    assert messages == [["USER: Read a.txt", "USER: And b.txt", "ASSISTANT: Both are empty."]]


def test_damaged_records_do_not_hide_the_rest(tmp_path):
    chats = tmp_path / "projects" / "-home-me-my-project" / "chats"
    chats.mkdir(parents=True)
    record = json.dumps(_record("user", None, {"text": "Read a.txt"})) + "\n"
    # The CLI stopped in the middle of a character
    cut_off = '{"type": "user", "message": {"parts": [{"text": "€'.encode()[:-1]
    (chats / f"{SESSION_ID}.jsonl").write_bytes(record.encode() + cut_off)

    documents = QwenReader().load_data(str(tmp_path))
    assert [document["text"].split("\n\n")[1:] for document in documents] == [["USER: Read a.txt"]]
