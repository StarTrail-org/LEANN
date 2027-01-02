## 2026-12-26: Filter MCP search results by metadata

- `leann_search` accepts an optional `metadata_filters` object using the same field
  and operator syntax as the CLI. Filters apply during retrieval, before the
  requested number of results is returned.
