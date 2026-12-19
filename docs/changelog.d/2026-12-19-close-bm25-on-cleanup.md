## 2026-12-19: Close the BM25 database when a searcher is cleaned up

- After a keyword or hybrid search, `LeannSearcher.cleanup()` and leaving a
  `with LeannSearcher(...)` block now close the SQLite connection to the BM25
  index. Previously each searcher kept its database file open for as long as
  the application held a reference to it.
