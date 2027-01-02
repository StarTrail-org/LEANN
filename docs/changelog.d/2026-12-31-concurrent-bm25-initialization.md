## 2026-12-31: Build a missing BM25 index once on concurrent first searches

- Concurrent keyword or hybrid searches on the same `LeannSearcher` now share
  BM25 initialization. When the SQLite index was missing, several threads
  could try to create its FTS5 table at once and fail the search.
