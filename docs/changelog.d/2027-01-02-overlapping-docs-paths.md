## 2027-01-02: Index a file once when `--docs` paths overlap

- `leann build` indexed a file once for every `--docs` path that covers it, for example with `--docs docs docs/guide` or a shell glob like `docs/**`. `leann search` then returned the same passage several times.
- `load_documents` in `packages/leann-core/src/leann/cli.py` now skips files that an earlier path already loaded. Existing indexes keep their duplicates until they are rebuilt, for example with `leann build --force`.
