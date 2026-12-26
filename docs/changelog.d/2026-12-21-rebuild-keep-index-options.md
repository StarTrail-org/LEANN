## 2026-12-21: `leann rebuild` keeps index options that a later update did not repeat

- `leann build` records its options for `leann rebuild` and `leann watch` to replay. A later
  `leann build` that only updates the index recorded its own command's options over them:
  `--graph-degree`, `--complexity` and `--num-threads` became "not given", and an index built with
  `--no-recompute` was recorded as `--recompute`, the default. The index itself did not change, but
  `leann rebuild --force` then silently built it with the defaults.
- A graph option that the last command did not give now takes the value in the index's metadata,
  also for indexes that an earlier version updated. An update without `--no-recompute` now records
  whether the index stores its embeddings, not the default `--recompute`.
