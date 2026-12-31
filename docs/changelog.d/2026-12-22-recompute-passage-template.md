## 2026-12-22: document prompt template on recomputed passages

- `leann search` and `leann ask` with recompute embed passages with the document template the
  index was built with; the HNSW and DiskANN embedding servers no longer lose it. Queries still
  get only the query template.
