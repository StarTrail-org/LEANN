## 2026-12-28: Honor custom database filenames in `apps.imessage_rag` and `IMessageReader`

- `python -m apps.imessage_rag --db-path /path/to/copy.db` stripped the filename and appended
  `chat.db`, opening a different database in that directory or returning no messages when no
  `chat.db` existed alongside the backup.
- `IMessageRAG.load_data()` now passes `--db-path` directly, and both `IMessageReader`
  implementations (`apps/imessage_data/imessage_reader.py` and `leann.readers`) accept either a
  database file path or a directory containing `chat.db`.
