## 2026-12-23: The MCP server reads its requests as UTF-8

- On Windows with Python older than 3.15, `leann_mcp` decoded its stdin with the ANSI code page,
  while MCP clients send UTF-8. A `leann_search` for `crème brûlée` searched for `crÃ¨me brÃ»lÃ©e`,
  and `leann_status` did not find an index with a non-ASCII name.
- The server now sets stdin to UTF-8 at startup, as the CLI already does for its output. Indexes
  do not need to be rebuilt.
