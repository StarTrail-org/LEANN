## 2026-12-23: Keep the index settings when `leann_build` gets no index name

- The MCP tool `leann_build` looked up the backend and embedding model of an existing
  index only when `index_name` was given. Without it the CLI updates the index named
  after the project directory, so after a file edit an HNSW index was rebuilt as IVF,
  and an index with another embedding model was rebuilt with the default model.
- The tool now looks up that index too.
