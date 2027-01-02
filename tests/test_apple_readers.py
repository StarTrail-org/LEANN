"""Regression tests for Apple Mail, Apple Calendar, and iMessage readers."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from leann.readers import AppleCalendarReader, AppleMailReader, IMessageReader


def test_imessage_cocoa_timestamp_uses_utc_epoch(monkeypatch):
    reader = IMessageReader()
    cocoa_ns = 1_000_000_000  # 2001-01-01 00:00:01 UTC
    expected_unix = datetime(2001, 1, 1, tzinfo=timezone.utc).timestamp() + 1

    if hasattr(time, "tzset"):
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
    try:
        expected = datetime.fromtimestamp(expected_unix).strftime("%Y-%m-%d %H:%M:%S")
        assert reader._convert_cocoa_timestamp(cocoa_ns) == expected
    finally:
        if hasattr(time, "tzset"):
            monkeypatch.undo()
            time.tzset()


def test_imessage_reader_handles_null_date_without_dropping_messages(tmp_path):
    db_path = tmp_path / "chat.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, chat_identifier TEXT, display_name TEXT);
        CREATE TABLE message (
            ROWID INTEGER PRIMARY KEY,
            text TEXT,
            date INTEGER,
            is_from_me INTEGER,
            service TEXT,
            handle_id INTEGER
        );
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
        INSERT INTO handle VALUES (1, '+15551234567');
        INSERT INTO chat VALUES (1, '+15551234567', 'Alice');
        INSERT INTO message VALUES (1, 'Missing date', NULL, 0, 'iMessage', 1);
        INSERT INTO message VALUES (2, 'Valid date', 1000000000, 1, 'iMessage', 1);
        INSERT INTO chat_message_join VALUES (1, 1), (1, 2);
        """
    )
    conn.commit()
    conn.close()

    reader = IMessageReader()
    assert reader._convert_cocoa_timestamp(None) == "Unknown"

    messages = reader._read_messages_from_db(db_path)
    assert [m["text"] for m in messages] == ["Missing date", "Valid date"]
    assert messages[0]["timestamp"] == "Unknown"
    assert messages[1]["timestamp"] != "Unknown"


def test_apps_imessage_cocoa_timestamp_uses_utc_epoch(monkeypatch):
    from apps.imessage_data.imessage_reader import IMessageReader as AppsIMessageReader

    reader = AppsIMessageReader()
    # 2020-07-01 20:00:00 in America/New_York (EDT, UTC-4) is 2020-07-02
    # 00:00:00 UTC; a naive 2001-01-01 epoch would shift it by the offset
    # difference between January (EST) and July (EDT).
    cocoa_ns = int(
        (
            datetime(2020, 7, 2, tzinfo=timezone.utc) - datetime(2001, 1, 1, tzinfo=timezone.utc)
        ).total_seconds()
        * 1_000_000_000
    )

    if hasattr(time, "tzset"):
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
    try:
        # Derive the expectation instead of hard-coding the America/New_York
        # rendering: time.tzset() does not exist on Windows, so TZ never takes
        # effect there and the reader renders in the runner's own UTC. The
        # hard-coded "2020-07-01 20:00:00" therefore failed on every Windows job
        # as soon as the suite could be collected at all.
        expected = datetime.fromtimestamp(
            datetime(2020, 7, 2, tzinfo=timezone.utc).timestamp()
        ).strftime("%Y-%m-%d %H:%M:%S")
        assert reader._convert_cocoa_timestamp(cocoa_ns) == expected
    finally:
        if hasattr(time, "tzset"):
            monkeypatch.undo()
            time.tzset()


def test_apps_imessage_reader_handles_null_date_without_dropping_messages(tmp_path):
    from apps.imessage_data.imessage_reader import IMessageReader as AppsIMessageReader

    db_path = tmp_path / "chat.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, chat_identifier TEXT, display_name TEXT);
        CREATE TABLE message (
            ROWID INTEGER PRIMARY KEY,
            text TEXT,
            date INTEGER,
            is_from_me INTEGER,
            service TEXT,
            handle_id INTEGER
        );
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
        INSERT INTO handle VALUES (1, '+15551234567');
        INSERT INTO chat VALUES (1, '+15551234567', 'Alice');
        INSERT INTO message VALUES (1, 'Missing date', NULL, 0, 'iMessage', 1);
        INSERT INTO message VALUES (2, 'Valid date', 1000000000, 1, 'iMessage', 1);
        INSERT INTO chat_message_join VALUES (1, 1), (1, 2);
        """
    )
    conn.commit()
    conn.close()

    reader = AppsIMessageReader()
    messages = reader._read_messages_from_db(db_path)
    assert [m["text"] for m in messages] == ["Missing date", "Valid date"]
    assert messages[0]["timestamp"] == "Unknown"
    assert messages[1]["timestamp"] != "Unknown"


def test_apple_mail_reader_includes_wal_rows_without_tmp_copy(tmp_path, monkeypatch):
    mail_dir = tmp_path / "Library" / "Mail" / "V10" / "MailData"
    mail_dir.mkdir(parents=True)
    db_path = mail_dir / "Envelope Index"

    source = sqlite3.connect(db_path)
    assert source.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    source.executescript(
        """
        CREATE TABLE messages (ROWID INTEGER PRIMARY KEY, subject TEXT, sender TEXT, date_sent REAL);
        CREATE TABLE message_snippets (message_id INTEGER, snippet TEXT);
        """
    )
    source.commit()
    source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    source.execute("INSERT INTO messages VALUES (1, 'WAL Subject', 'alice@example.com', 1000)")
    source.execute("INSERT INTO message_snippets VALUES (1, 'WAL body snippet')")
    source.commit()

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    tmp_copy = Path("/tmp/leann_mail_index_copy")

    try:
        docs = AppleMailReader().load_data()
    finally:
        source.close()

    assert not tmp_copy.exists()
    assert len(docs) == 1
    assert docs[0].metadata["subject"] == "WAL Subject"
    assert "WAL body snippet" in docs[0].text


def test_apple_calendar_reader_includes_wal_rows_without_tmp_copy(tmp_path, monkeypatch):
    cal_dir = tmp_path / "Library" / "Calendars"
    cal_dir.mkdir(parents=True)
    db_path = cal_dir / "Calendar Cache"

    source = sqlite3.connect(db_path)
    assert source.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    source.execute(
        """
        CREATE TABLE CI_EVENT (
            summary TEXT,
            description TEXT,
            location TEXT,
            start_date REAL,
            end_date REAL
        )
        """
    )
    source.commit()
    source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    source.execute(
        "INSERT INTO CI_EVENT VALUES (?, ?, ?, ?, ?)",
        ("WAL Standup", "Daily sync", "Room A", 1000.0, 2800.0),
    )
    source.commit()

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    tmp_copy = Path("/tmp/leann_calendar_index_copy")

    try:
        docs = AppleCalendarReader().load_data()
    finally:
        source.close()

    assert not tmp_copy.exists()
    assert len(docs) == 1
    assert docs[0].metadata["event"] == "WAL Standup"
    assert "Daily sync" in docs[0].text


@pytest.mark.parametrize("reader_cls", [AppleMailReader, AppleCalendarReader])
def test_apple_readers_do_not_use_predictable_tmp_copy(tmp_path, monkeypatch, reader_cls):
    import shutil

    def fail_copy(*_args, **_kwargs):
        raise AssertionError("Should not copy SQLite database via shutil.copy2")

    if reader_cls is AppleMailReader:
        db_dir = tmp_path / "Library" / "Mail" / "V10" / "MailData"
        db_dir.mkdir(parents=True)
        db_path = db_dir / "Envelope Index"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE messages (ROWID INTEGER PRIMARY KEY, subject TEXT, sender TEXT, date_sent REAL);
            CREATE TABLE message_snippets (message_id INTEGER, snippet TEXT);
            INSERT INTO messages VALUES (1, 'Hello', 'a@b.com', 1000);
            INSERT INTO message_snippets VALUES (1, 'Snippet');
            """
        )
        conn.commit()
        conn.close()
    else:
        db_dir = tmp_path / "Library" / "Calendars"
        db_dir.mkdir(parents=True)
        db_path = db_dir / "Calendar Cache"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE CI_EVENT (summary TEXT, description TEXT, location TEXT, start_date REAL, end_date REAL)"
        )
        conn.execute("INSERT INTO CI_EVENT VALUES ('Sync', 'Desc', 'Loc', 1000.0, 2000.0)")
        conn.commit()
        conn.close()

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(shutil, "copy2", fail_copy)

    docs = reader_cls().load_data()
    assert len(docs) == 1


def _create_imessage_db(db_path: Path, message_text: str) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, chat_identifier TEXT, display_name TEXT);
        CREATE TABLE message (
            ROWID INTEGER PRIMARY KEY,
            text TEXT,
            date INTEGER,
            is_from_me INTEGER,
            service TEXT,
            handle_id INTEGER
        );
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
        INSERT INTO handle VALUES (1, '+15551234567');
        INSERT INTO chat VALUES (1, '+15551234567', 'Alice');
        INSERT INTO chat_message_join VALUES (1, 1);
        """
    )
    conn.execute(
        "INSERT INTO message VALUES (1, ?, 1000000000, 0, 'iMessage', 1)",
        (message_text,),
    )
    conn.commit()
    conn.close()


def test_imessage_readers_accept_custom_db_file_and_directory(tmp_path):
    from apps.imessage_data.imessage_reader import IMessageReader as AppsIMessageReader

    default_db = tmp_path / "chat.db"
    backup_db = tmp_path / "backup_2026.db"
    _create_imessage_db(default_db, "from default chat db")
    _create_imessage_db(backup_db, "from named backup db")

    for reader_cls in (IMessageReader, AppsIMessageReader):
        backup_docs = reader_cls().load_data(input_dir=str(backup_db))
        assert len(backup_docs) == 1
        assert "from named backup db" in backup_docs[0].text
        assert "from default chat db" not in backup_docs[0].text

        explicit_chat_docs = reader_cls().load_data(input_dir=str(default_db))
        assert len(explicit_chat_docs) == 1
        assert "from default chat db" in explicit_chat_docs[0].text

        dir_docs = reader_cls().load_data(input_dir=str(tmp_path))
        assert len(dir_docs) == 1
        assert "from default chat db" in dir_docs[0].text


def test_imessage_rag_db_path_reads_named_file_and_directory(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from apps.imessage_rag import IMessageRAG

    default_db = tmp_path / "chat.db"
    backup_db = tmp_path / "backup_2026.db"
    _create_imessage_db(default_db, "from sibling chat db")
    _create_imessage_db(backup_db, "from selected backup db")

    alone_dir = tmp_path / "alone"
    alone_dir.mkdir()
    alone_db = alone_dir / "copy.db"
    _create_imessage_db(alone_db, "from standalone copy db")

    def _make_args(db_path: Path) -> SimpleNamespace:
        return SimpleNamespace(
            db_path=str(db_path),
            concatenate_conversations=True,
            no_concatenate_conversations=False,
            chunk_size=1000,
            chunk_overlap=200,
            max_items=-1,
        )

    rag = IMessageRAG()

    backup_chunks = asyncio.run(rag.load_data(_make_args(backup_db)))
    backup_text = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in backup_chunks)
    assert "from selected backup db" in backup_text
    assert "from sibling chat db" not in backup_text

    alone_chunks = asyncio.run(rag.load_data(_make_args(alone_db)))
    alone_text = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in alone_chunks)
    assert "from standalone copy db" in alone_text

    dir_chunks = asyncio.run(rag.load_data(_make_args(tmp_path)))
    dir_text = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in dir_chunks)
    assert "from sibling chat db" in dir_text
