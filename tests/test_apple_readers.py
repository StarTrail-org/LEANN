"""Regression tests for Apple Mail, Apple Calendar, and iMessage readers."""

from __future__ import annotations

import importlib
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
        ALTER TABLE message ADD COLUMN attributedBody BLOB;
        INSERT INTO handle VALUES (1, '+15551234567');
        INSERT INTO chat VALUES (1, '+15551234567', 'Alice');
        INSERT INTO message VALUES (1, 'Missing date', NULL, 0, 'iMessage', 1, NULL);
        INSERT INTO message VALUES (2, 'Valid date', 1000000000, 1, 'iMessage', 1, NULL);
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
        ALTER TABLE message ADD COLUMN attributedBody BLOB;
        INSERT INTO handle VALUES (1, '+15551234567');
        INSERT INTO chat VALUES (1, '+15551234567', 'Alice');
        INSERT INTO message VALUES (1, 'Missing date', NULL, 0, 'iMessage', 1, NULL);
        INSERT INTO message VALUES (2, 'Valid date', 1000000000, 1, 'iMessage', 1, NULL);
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


def _attributed_body(text: str) -> bytes:
    """A synthetic ``attributedBody``, laid out as macOS NSArchiver writes it."""
    head = bytes.fromhex(
        "040b73747265616d747970656481e803840140848484194e534d757461626c6541747472696275746564"
        "537472696e67008484124e5341747472696275746564537472696e67008484084e534f626a6563740085"
        "928484840f4e534d757461626c65537472696e67018484084e53537472696e67019584012b"
    )
    data = text.encode("utf-8")
    if len(data) < 128:
        length = bytes([len(data)])
    elif len(data) < 32768:
        length = b"\x81" + len(data).to_bytes(2, "little")
    else:
        length = b"\x82" + len(data).to_bytes(4, "little")
    return head + length + data + b"\x86"


@pytest.mark.parametrize("text", ["Café 👋 中文", "a" * 127, "b" * 128, "c" * 32768])
def test_decode_attributed_body_reads_every_length_encoding(text):
    from leann.readers import decode_attributed_body

    assert decode_attributed_body(_attributed_body(text)) == text


@pytest.mark.parametrize(
    "blob",
    [
        None,
        "not a blob",
        _attributed_body("no header")[4:],
        _attributed_body("metadata").replace(b"AttributedString", b"AttributedThings"),
        _attributed_body("Hello 👋")[:-3],  # cut inside the emoji
        _attributed_body("x").replace(b"+\x01x", b"+\x83x"),  # unknown length marker
        _attributed_body("\ufffd"),  # app message with no words
    ],
)
def test_decode_attributed_body_returns_nothing_for_unreadable_values(blob):
    from leann.readers import decode_attributed_body

    assert decode_attributed_body(blob) == ""


@pytest.mark.parametrize("reader_module", ["leann.readers", "apps.imessage_data.imessage_reader"])
def test_imessage_reader_reads_text_kept_only_in_attributed_body(tmp_path, reader_module):
    db_path = tmp_path / "chat.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE handle (ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, chat_identifier TEXT, display_name TEXT);
        CREATE TABLE message (
            ROWID INTEGER PRIMARY KEY,
            text TEXT,
            attributedBody BLOB,
            date INTEGER,
            is_from_me INTEGER,
            service TEXT,
            handle_id INTEGER
        );
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
        """
    )
    rows = [
        (1, "Plain column", _attributed_body("ignored"), 1),
        (2, None, _attributed_body("Only in the body"), 2),
        (3, "", _attributed_body("Empty text column"), 3),
        (4, None, _attributed_body("\ufffc"), 4),  # attachment with no words
        (5, None, None, 5),
        (6, None, "not a blob", 6),  # must not abort the whole read
    ]
    conn.executemany("INSERT INTO message VALUES (?, ?, ?, ?, 0, 'iMessage', NULL)", rows)
    conn.execute(  # TEXT that is not valid UTF-8 must not abort the read either
        "INSERT INTO message VALUES (7, NULL, CAST(x'ff' AS TEXT), 7, 0, 'iMessage', NULL)"
    )
    conn.commit()
    conn.close()

    reader = importlib.import_module(reader_module).IMessageReader()
    messages = reader._read_messages_from_db(db_path)

    assert [m["text"] for m in messages] == [
        "Plain column",
        "Only in the body",
        "Empty text column",
    ]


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
