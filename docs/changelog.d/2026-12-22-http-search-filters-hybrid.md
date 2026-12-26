## 2026-12-22: HTTP search accepts `metadata_filters` and `vector_weight`

- `POST /indexes/{name}/search` now takes the same `metadata_filters` and
  `vector_weight` options as `LeannSearcher.search()`, so HTTP clients can
  filter by metadata and run hybrid (vector + BM25) search. Both are optional;
  omitting them keeps the previous behaviour. `vector_weight` outside 0.0-1.0
  is rejected with a 422.
