## 2026-12-19: Respect integer passage ID zero during incremental updates

- `update_index()` now checks an explicit integer ID of `0` for duplicates
  just like `"0"`. When an IVF update removes the old passage and appends
  both auto-numbered and explicitly numbered passages, `0` stays with the
  passage that requested it, even if an auto-numbered passage came first.
