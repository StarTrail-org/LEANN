## 2026-12-27: Keep the request ID on invalid MCP tool calls

- When a `tools/call` request lacked a tool name, the server replied with a null ID.
  Clients could not match the error to the pending request.
- Invalid tool names and non-object arguments now return JSON-RPC error `-32602`
  with the original ID. Failures inside a tool still use `isError`.
