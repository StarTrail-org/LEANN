## 2026-12-27: HTTP search rejects out-of-range options

- `POST /indexes/{name}/search` now validates its options the way
  `LeannSearcher.search()` documents them: `top_k`, `complexity` and
  `beam_width` must be positive, `prune_ratio` must lie in 0.0-1.0, and
  `pruning_strategy` must be `global`, `local` or `proportional`. Out-of-range
  values are rejected with a 422 instead of reaching the search backend (a
  negative `top_k` previously reached the BM25 query as `LIMIT -1`, returning
  every match).
