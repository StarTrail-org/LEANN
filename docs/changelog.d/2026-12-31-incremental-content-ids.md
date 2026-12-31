## 2026-12-31: Keep content-based passage IDs during incremental builds

- Adding files to an index built with `--id-scheme content-hash` assigned different IDs than a full build. Moving a file in an IVF index broke references to its unchanged passages.
- Incremental HNSW appends and IVF updates now use the stored ID scheme. For IVF indexes with content-based IDs, the CLI rejects duplicate replacement text before removing old passages.
