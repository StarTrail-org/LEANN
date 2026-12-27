import sqlite3
from pathlib import Path

from apps.history_data.history import FirefoxHistoryReader


def create_firefox_database(profile_dir: Path) -> sqlite3.Connection:
    """Create a small Firefox history database for testing."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    db_path = profile_dir / "places.sqlite"

    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE moz_places (
            id INTEGER PRIMARY KEY,
            url TEXT,
            title TEXT,
            visit_count INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE moz_historyvisits (
            id INTEGER PRIMARY KEY,
            place_id INTEGER,
            visit_date INTEGER
        )
        """
    )
    conn.commit()
    return conn


def add_history(conn, place_id, url, title, visit_count, visit_date):
    conn.execute(
        "INSERT INTO moz_places VALUES (?, ?, ?, ?)",
        (place_id, url, title, visit_count),
    )
    conn.execute(
        "INSERT INTO moz_historyvisits (place_id, visit_date) VALUES (?, ?)",
        (place_id, visit_date),
    )
    conn.commit()


def test_reads_firefox_history(tmp_path):
    profile_dir = tmp_path / "firefox"
    conn = create_firefox_database(profile_dir)

    add_history(conn, 1, "https://example.com", "Example", 3, 2000000)
    conn.close()

    documents = FirefoxHistoryReader().load_data(str(profile_dir))

    assert len(documents) == 1
    assert documents[0].metadata["url"] == "https://example.com"
    assert documents[0].metadata["title"] == "Example"
    assert documents[0].metadata["domain"] == "example.com"
    assert documents[0].metadata["visit_count"] == 3


def test_returns_newest_history_first(tmp_path):
    profile_dir = tmp_path / "firefox"
    conn = create_firefox_database(profile_dir)

    add_history(conn, 1, "https://example.com/old", "Old", 1, 1000000)
    add_history(conn, 2, "https://example.com/recent", "Recent", 2, 3000000)
    conn.close()

    documents = FirefoxHistoryReader().load_data(str(profile_dir))

    assert [doc.metadata["url"] for doc in documents] == [
        "https://example.com/recent",
        "https://example.com/old",
    ]


def test_handles_null_title(tmp_path):
    profile_dir = tmp_path / "firefox"
    conn = create_firefox_database(profile_dir)

    add_history(conn, 1, "https://example.com", None, 1, 1000000)
    conn.close()

    documents = FirefoxHistoryReader().load_data(str(profile_dir))

    assert documents[0].metadata["title"] == "https://example.com"


def test_respects_max_count(tmp_path):
    profile_dir = tmp_path / "firefox"
    conn = create_firefox_database(profile_dir)

    add_history(conn, 1, "https://example.com/one", "One", 1, 1000000)
    add_history(conn, 2, "https://example.com/two", "Two", 2, 2000000)
    add_history(conn, 3, "https://example.com/three", "Three", 3, 3000000)
    conn.close()

    documents = FirefoxHistoryReader().load_data(str(profile_dir), max_count=2)

    assert len(documents) == 2
    assert documents[0].metadata["url"] == "https://example.com/three"


def test_handles_missing_profile(tmp_path):
    missing_profile = tmp_path / "missing"

    documents = FirefoxHistoryReader().load_data(str(missing_profile))

    assert documents == []


def test_reads_history_from_wal_database(tmp_path):
    profile_dir = tmp_path / "firefox"
    profile_dir.mkdir()

    db_path = profile_dir / "places.sqlite"
    conn = sqlite3.connect(db_path)

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE moz_places (
            id INTEGER PRIMARY KEY,
            url TEXT,
            title TEXT,
            visit_count INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE moz_historyvisits (
            id INTEGER PRIMARY KEY,
            place_id INTEGER,
            visit_date INTEGER
        )
        """
    )
    conn.commit()

    add_history(conn, 1, "https://example.com/wal", "WAL Example", 1, 2000000)

    documents = FirefoxHistoryReader().load_data(str(profile_dir))

    conn.close()

    assert len(documents) == 1
    assert documents[0].metadata["url"] == "https://example.com/wal"
