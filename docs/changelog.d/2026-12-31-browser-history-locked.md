## 2026-12-31: Read Chrome history while its database is locked

- Chromium keeps its `History` database in SQLite's exclusive locking mode. The reader in
  `apps/history_data` then indexed nothing and reported `database is locked`, and
  `leann.readers.ChromeHistoryReader` never returned, because `Connection.backup()` retries a
  locked source without a limit.
- Both readers now copy `History`, with its rollback journal or WAL file, into a private
  temporary directory that is deleted right away, and read the copy
  (`leann.readers.open_browser_history_snapshot`). The copy is not atomic, so a write by the
  browser during the copy can still make one run fail or return mixed rows.
