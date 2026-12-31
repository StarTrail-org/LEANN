## 2026-12-22: Write the BM25 index when building from precomputed embeddings

- `build_index_from_arrays()` and `build_index_from_embeddings()` wrote no BM25
  index, so every new searcher process rebuilt it from all passages on its first
  keyword or hybrid search, and that search failed in a read-only index directory.
- Both now write it at build time, as `build_index()` does.
