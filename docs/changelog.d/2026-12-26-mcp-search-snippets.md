## 2026-12-26: Preserve code snippets in MCP search results

- `leann_search` keeps the first line's indentation and trailing spaces in retrieved code.
- Markdown examples with their own code fences stay inside the result, so later matches
  remain separate. Existing indexes work without a rebuild.
