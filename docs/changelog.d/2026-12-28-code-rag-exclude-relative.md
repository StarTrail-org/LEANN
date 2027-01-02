## 2026-12-28: Match `--exclude-dirs` against repo-relative paths in `apps.code_rag`

- `python -m apps.code_rag` matched `--exclude-dirs` against every component of the full file path,
  so any repository stored under a parent directory named `build`, `target`, or `dist` produced
  zero indexed files.
- `CodeRAG.load_data()` now checks `--exclude-dirs` against path components relative to
  `--repo-dir`, preserving file-name and nested-directory exclusions inside the repository while
  ignoring excluded names in parent directories above it.
