## 2026-12-28: Remove passages from the BM25 index in one pass

- Updating an IVF index read the whole BM25 table once for every removed passage. It now reads the
  table once per update: removing 200 of 22,794 passages took 0.06 s instead of 3.0 s. The index
  format and search results do not change.
