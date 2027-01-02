## 2026-12-27: document prompt template in every embedding mode

- `--embedding-prompt-template` now also applies to documents in the `sentence-transformers`
  (default), `mlx` and `gemini` modes. They ignored it, while queries still got the query template.
  Rebuild an index that was built with a template in one of these modes (`leann build --force`).
