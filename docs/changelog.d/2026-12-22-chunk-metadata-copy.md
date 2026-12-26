## 2026-12-22: Give each traditional chunk its own metadata

- `create_traditional_chunks()` no longer hands the same metadata dict to
  every chunk of a document. With `--use-ast-chunking`, an incremental
  `leann build` gave every chunk of a non-code file the same passage ID.
