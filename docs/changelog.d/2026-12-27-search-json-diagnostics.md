## 2026-12-27: Keep search diagnostics out of JSON results

- `leann search --json` sends Python backend messages to stderr. A successful
  search after an embedding server fallback now returns a readable JSON array
  to CLI scripts and MCP clients.
