import importlib.util
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest


def _stub_module(name: str) -> Any:
    """A stand-in module object whose attributes are set dynamically below."""
    return types.ModuleType(name)


try:
    from llama_index.core import Document as _Document
except ModuleNotFoundError:
    llama_index = _stub_module("llama_index")
    llama_index_core = _stub_module("llama_index.core")
    llama_index_readers = _stub_module("llama_index.core.readers")
    llama_index_base = _stub_module("llama_index.core.readers.base")

    class _Document:
        def __init__(self, text, metadata):
            self.text = text
            self.metadata = metadata

    class _BaseReader:
        pass

    llama_index_core.Document = _Document
    llama_index_base.BaseReader = _BaseReader
    sys.modules["llama_index"] = llama_index
    sys.modules["llama_index.core"] = llama_index_core
    sys.modules["llama_index.core.readers"] = llama_index_readers
    sys.modules["llama_index.core.readers.base"] = llama_index_base

readers_path = Path(__file__).parents[1] / "packages/leann-core/src/leann/readers.py"
readers_spec = importlib.util.spec_from_file_location("leann_readers", readers_path)
assert readers_spec is not None and readers_spec.loader is not None
readers = importlib.util.module_from_spec(readers_spec)
readers_spec.loader.exec_module(readers)
ChromeHistoryReader = readers.ChromeHistoryReader


def test_chrome_history_reader_includes_rows_still_in_wal(tmp_path, monkeypatch):
    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    history_path = profile_dir / "History"

    source = sqlite3.connect(history_path)
    assert source.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    source.execute(
        """
        CREATE TABLE urls (
            last_visit_time INTEGER,
            url TEXT,
            title TEXT,
            visit_count INTEGER,
            typed_count INTEGER,
            hidden INTEGER
        )
        """
    )
    source.commit()
    source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    source.execute(
        "INSERT INTO urls VALUES (?, ?, ?, ?, ?, ?)",
        (13300000000000000, "https://example.com/recent", "Recent page", 1, 0, 0),
    )
    source.commit()

    isolated_copy = tmp_path / "main-database-only"
    legacy_temp_path = "/tmp/leann_history_index_copy"
    real_connect = sqlite3.connect
    real_copy2 = shutil.copy2
    real_exists = os.path.exists

    def redirected_connect(database, *args, **kwargs):
        if os.fspath(database) == legacy_temp_path:
            database = isolated_copy
        return real_connect(database, *args, **kwargs)

    def redirected_copy(source_path, _destination, *args, **kwargs):
        return real_copy2(source_path, isolated_copy, *args, **kwargs)

    def redirected_exists(path):
        if os.fspath(path) == legacy_temp_path:
            return False
        return real_exists(path)

    monkeypatch.setattr(readers.sqlite3, "connect", redirected_connect)
    monkeypatch.setattr(shutil, "copy2", redirected_copy)
    monkeypatch.setattr(readers.os.path, "exists", redirected_exists)

    documents = ChromeHistoryReader().load_data(str(profile_dir))
    source.close()

    assert [document.metadata["url"] for document in documents] == ["https://example.com/recent"]


# Holds a History file the way Chromium does while it runs: exclusive locking mode, so SQLite
# lets nobody else read it. The one-page cache pushes uncommitted rows into the files, so a
# reader also needs the rollback journal (or WAL) to get the committed titles.
_BROWSER = """
import sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("PRAGMA locking_mode=EXCLUSIVE")
db.execute(f"PRAGMA journal_mode={sys.argv[2]}")
db.execute(
    "CREATE TABLE urls (last_visit_time INTEGER, url TEXT, title TEXT,"
    " visit_count INTEGER, typed_count INTEGER, hidden INTEGER)"
)
db.execute("BEGIN")
db.executemany(
    "INSERT INTO urls VALUES (?, ?, ?, 1, 0, 0)",
    [(13300000000000000 + i, f"https://example.com/{i}", f"Page {i}") for i in range(2000)],
)
db.execute("COMMIT")
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN")
db.execute("UPDATE urls SET title = 'uncommitted'")
print("locked", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("journal_mode", ["truncate", "wal"])
@pytest.mark.parametrize("source", ["core", "app"])
def test_history_is_read_while_the_browser_holds_it(tmp_path, source, journal_mode):
    if source == "app":
        from apps.history_data.history import ChromeHistoryReader as Reader
    else:
        Reader = ChromeHistoryReader

    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    browser = subprocess.Popen(
        [sys.executable, "-c", _BROWSER, str(profile_dir / "History"), journal_mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    documents = []
    try:
        assert browser.stdout is not None
        assert browser.stdout.readline() == "locked\n"
        # In a thread, so that a reader that waits for the lock fails instead of hanging.
        reading = threading.Thread(
            target=lambda: documents.extend(
                Reader().load_data(chrome_profile_path=str(profile_dir), max_count=5000)
            ),
            daemon=True,
        )
        reading.start()
        reading.join(timeout=30)
        assert not reading.is_alive(), "the reader is still waiting for the lock"
    finally:
        browser.communicate()

    titles = [document.metadata["title"] for document in documents]
    assert titles == [f"Page {i}" for i in reversed(range(2000))]


def test_app_reader_reads_with_a_leann_core_that_has_no_snapshot(tmp_path, monkeypatch):
    # The apps also run against the released leann-core, which may be older than the checkout.
    history = sqlite3.connect(tmp_path / "History")
    history.execute(
        "CREATE TABLE urls (last_visit_time INTEGER, url TEXT, title TEXT,"
        " visit_count INTEGER, typed_count INTEGER, hidden INTEGER)"
    )
    history.execute("INSERT INTO urls VALUES (13300000000000000, 'https://a.test', 'A', 1, 0, 0)")
    history.commit()
    history.close()

    monkeypatch.setitem(sys.modules, "leann.readers", _stub_module("leann.readers"))
    app_path = Path(__file__).parents[1] / "apps/history_data/history.py"
    spec = importlib.util.spec_from_file_location("history_with_old_core", app_path)
    assert spec is not None and spec.loader is not None
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    documents = app.ChromeHistoryReader().load_data(chrome_profile_path=str(tmp_path))

    assert [document.metadata["title"] for document in documents] == ["A"]
